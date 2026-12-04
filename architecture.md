# Technical Architecture

## 1. Architecture goals

The architecture separates offline experiment work from online inference while forcing each model family to reuse its own training-time transformations during inference. It supports exactly four model families: Gaussian Naive Bayes, Random Forest, Support Vector Machine, and Convolutional Neural Network.

Key design properties are reproducibility, prevention of data leakage, fast local inference, auditable artifacts, and a small Streamlit surface that cannot instantiate arbitrary estimators.

## 2. System context

There are two execution paths:

1. **Offline training path:** validate images, assign fixed patient-grouped data splits, develop the three classical pipelines and one transfer-learned CNN under their locked protocols, evaluate them, and persist artifacts plus reports.
2. **Online inference path:** load one selected trusted artifact, validate an uploaded image, apply the exact stored feature or tensor-transform configuration, and show the prediction and model context.

The dashboard never trains models. Training scripts never depend on Streamlit.

## 3. End-to-end data flow

```text
NIH cell images
data/raw/cell_images/{Parasitized,Uninfected}
                |
                v
       Dataset validation + manifest
  (label, patient ID, dimensions, checksum, duplicate group)
                |
                v
     Fixed grouped stratified split manifest
          70% train / 15% val / 15% test
                |
                v
             Model-family branch
          /                         \
         v                           v
 Classical: padded 64 x 64    CNN: padded 128 x 128 RGB
 HOG + LBP + HSV (1,838)      pretrained-weight normalization
         |                           |
         v                           v
 GNB / RF / selected SVM      selected EfficientNetB0 or ResNet50
         \                           /
          v                         v
 grouped development -> frozen protocol -> one-time test evaluation
                |
                v
 joblib or weights-only artifact + metadata + metrics + figures
                |
                v
 Streamlit model selector -> image upload -> model-family transform
                |
                v
  class + native model score + latency + disclaimer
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
|-- docs/
|   |-- agent-instructions/           # shared agent workflow and file map
|   |-- quality/                      # manual verification guidance
|   |-- specifications/               # modeling decisions, roadmap, conflicts
|   |-- project-handoff.md            # current verified state and next action
|   `-- project-overview.md           # stable project identity and authorities
|-- legacy/
|   `-- pre-consultation/README.md    # historical baseline access
|-- models/
|   |-- gaussian_naive_bayes/         # pipeline.joblib + metadata.json
|   |-- random_forest/                # pipeline.joblib + metadata.json
|   |-- svm/                          # pipeline.joblib + metadata.json
|   `-- cnn/                          # weights.pt + metadata.json
|-- notebooks/                        # exploration only; no production logic
|-- reports/
|   |-- figures/
|   |-- environment.json
|   |-- model_comparison.csv
|   `-- final_test_metrics.json
|-- src/
|   `-- malaria_detection/
|       |-- __init__.py
|       |-- artifact_publication.py
|       |-- artifacts.py
|       |-- classical_validation.py
|       |-- cnn_geometry_audit.py
|       |-- cnn_stability_runner.py
|       |-- comparison_figures.py
|       |-- config.py
|       |-- environment_report.py
|       |-- feature_extraction.py
|       |-- final_evaluation_runner.py
|       |-- final_refit_runner.py
|       |-- inference.py
|       |-- manifest.py
|       |-- patient_bootstrap.py
|       |-- preprocessing.py
|       |-- classical/
|       |   |-- __init__.py
|       |   |-- classical_search.py
|       |   |-- classical_selection_benchmark.py
|       |   |-- classical_validation.py
|       |   |-- feature_cache.py
|       |   |-- feature_extraction.py
|       |   |-- features.py
|       |   `-- registry.py
|       |-- cnn/
|       |   |-- __init__.py
|       |   |-- cnn_data.py
|       |   |-- cnn_feasibility.py
|       |   |-- cnn_feasibility_runner.py
|       |   |-- cnn_stability_runner.py
|       |   `-- cnn_training.py
|       |-- dataset/
|       |   |-- __init__.py
|       |   |-- data.py
|       |   |-- folds.py
|       |   `-- manifest.py
|       |-- finalization/
|       |   |-- __init__.py
|       |   |-- final_evaluation.py
|       |   |-- final_evaluation_runner.py
|       |   |-- final_refit.py
|       |   |-- final_refit_checkpoint.py
|       |   |-- final_refit_runner.py
|       |   `-- final_refit_training.py
|       `-- reporting/
|           |-- __init__.py
|           |-- cnn_geometry_audit.py
|           |-- comparison_figures.py
|           |-- environment_report.py
|           |-- foreground_mask_audit.py
|           `-- patient_bootstrap.py
|-- tests/
|   |-- test_config.py
|   |-- test_environment_report.py
|   |-- test_data.py
|   |-- test_manifest.py
|   |-- test_features.py
|   |-- test_feature_extraction.py
|   |-- test_feature_cache.py
|   |-- test_registry.py
|   |-- test_artifacts.py
|   `-- test_inference.py
|-- .gitignore
|-- AGENTS.md
|-- README.md
|-- requirements.txt
|-- requirements-dev.txt
|-- prd.md
|-- architecture.md
`-- tasks.md
```

The source subpackages group dataset identity, classical development, CNN
development, finalization, and reporting. Shared configuration, preprocessing,
artifact handling, and inference stay at the package root. Ten root modules are
CLI forwarders for existing command names; Python callers import implementations
from the subpackages. Package initializers do not eagerly import workflows.
The [maintenance inventory](docs/quality/source-refactoring-2026-12-05.md)
records command compatibility, persistence checks, and source identity rules.

The existing `data/raw/processed/` directory is not part of the proposed flow. Generated outputs belong in the top-level `data/processed/` directory so that raw inputs remain immutable.

## 5. Component responsibilities

### `config.py`

- Load and validate the JSON configuration.
- Define the canonical random seed, class mapping, paths, model-family preprocessing, feature parameters, split ratios, and schema version.
- Require aspect-preserving black square padding followed by 64 by 64 RGB
  bilinear resize for the classical feature path and 128 by 128 RGB bilinear
  resize for the CNN path. Changing either contract requires an intentional
  schema change, fingerprint invalidation, and model retraining.
- Reject unknown model keys and invalid feature settings.

### `environment_report.py`

- Record the observed Python runtime and installed versions of direct project dependencies.
- Write a human-readable JSON report to a caller-selected existing directory.
- Expose a `python -m malaria_detection.reporting.environment_report --output ...` command.

### `data.py`

- Discover images only from the two expected class directories.
- Decode images safely and collect dimensions/channel information.
- Compute canonical patient identity, content checksum, and duplicate-group identity.
- Derive `leakage_group_id` as the connected component of same-patient and exact-duplicate relationships.
- Keep raw files read-only.

### `manifest.py`

- Require exact agreement between discovered images and the two official
  patient-to-cell mappings.
- Build the dataset manifest and approximately stratified 70/15/15 split without separating any leakage component.
- Record immutable manifest and split fingerprints plus a JSON audit sidecar.
- Prove canonical-patient, SHA-256 duplicate, and merged-component partition
  disjointness before writing generated artifacts.
- Refuse to overwrite an existing sealed assignment unless the manifest,
  sidecar, and newly computed split fingerprints all match.

### `features.py`

- Center an RGB image on a square black canvas and resize it to the canonical
  64 by 64 classical representation without changing its aspect ratio.
- Extract HOG from grayscale intensity structure.
- Convert uniform LBP codes into a normalized histogram rather than retaining one value per pixel.
- Extract normalized HSV histograms to capture staining/color distribution.
- Concatenate HOG, LBP, then HSV in a fixed order and validate the 1,838-value vector length.

### `feature_cache.py`

- Calculate a feature fingerprint from every preprocessing and extraction
  parameter that affects the vector.
- Reuse the immutable manifest fingerprint as the feature-source fingerprint
  and combine both identities into one deterministic cache key.
- Store the feature matrix, binary labels, and stable manifest record IDs in
  NPZ format with a versioned JSON metadata sidecar.
- Bind the ordered NPZ contents to the sidecar with a content fingerprint and
  require IDs and labels to match the expected manifest row-for-row.
- Reject incomplete, stale, malformed, non-finite, reordered, or
  shape-incompatible caches before training can consume them.

Locked baseline feature settings:

| Feature | Initial setting | Purpose |
|---|---|---|
| HOG | 9 orientations, 8x8 pixels per cell, 2x2 cells per block, L2-Hys normalization, square-root transform, 1,764 values | Cell-edge and parasite-shape texture |
| LBP | uniform method, radius 3, 24 sampling points, one 26-bin foreground-only L1-normalized histogram | Local texture pattern |
| HSV histogram | 16 bins per channel, foreground-only L1 normalization, 48 values total | Stain and color distribution |

These parameters are locked for the baseline comparison. Any optional feature ablation follows the separately predeclared protocol without using the test partition.

### `feature_extraction.py`

- Authenticate the immutable manifest identity before dataset access.
- Reject cache destinations that resolve or are filesystem-equivalent to the
  configuration, manifest, or any manifest-listed image before extraction.
- Read images in manifest row order and verify each source checksum and decoded
  dimensions before preprocessing.
- Delegate every image through the canonical classical preprocessing and
  1,838-value feature-composition functions.
- Report completed-row progress without changing feature, label, or manifest-ID
  alignment.
- Write the completed matrix through the fingerprint-keyed atomic cache writer.

### `registry.py`

- Expose a closed mapping from four stable model keys to trusted training, artifact, and inference adapters.
- Apply fold-local standardization to Gaussian Naive Bayes and SVM; leave Random Forest unscaled.
- Keep PCA out of every baseline classical pipeline.
- Route the CNN through its allowlisted PyTorch/Torchvision backbone, tensor transforms, and weights-only artifact loader.
- Fail fast if a requested key is not in the allowlist.

### `train.py`

- Load the saved manifest and cached features.
- Reuse the configured five leakage-component-grouped, stratified folds for all classical searches.
- Dispatch the locked exhaustive GNB search, seeded randomized Random Forest search, exhaustive SVM search, or CNN feasibility/selection protocol by model key.
- Refit the chosen configuration on train plus validation only after model choices are frozen.
- Persist training duration, selected parameters, seed, split fingerprint, and package versions.

### `evaluate.py`

- Compute metrics with `Parasitized`/`1` as the positive class.
- Keep cross-validation, validation, and test results explicitly separated.
- Generate per-model confusion matrices, ROC curves, and the comparison table.
- Apply each predeclared recall-first selection rule without using the test partition.
- Evaluate the held-out test set once for the four frozen model-family pipelines after the optional-ablation scope gate.

### `artifacts.py`

- Save and load only local project artifacts.
- Validate artifact schema version, model key, artifact type, class order, and feature or transform fingerprint.
- Store each artifact under a fixed model directory with adjacent versioned JSON metadata; classical models use `pipeline.joblib` and the CNN uses a weights-only `weights.pt` state dictionary.
- Never deserialize a user-uploaded object.

### `inference.py`

- Accept decoded image bytes or a PIL image.
- Call the same preprocessing and feature extraction functions used for batch data.
- Dispatch through the selected model's allowlisted adapter and return its predicted label, native model score, score type, threshold or boundary, metadata, and elapsed time.
- Return a typed result object without importing Streamlit.

### `app/streamlit_app.py`

- Load only the selected final-refit pair from `models/final/<model_key>/`,
  using its historical `final_refit_pending_test` metadata profile.
- Before cache access on every prediction request, authenticate the checksum-pinned
  final-evaluation completion record and its binding to the current configuration,
  selected artifact/metadata bytes, dataset identities, and completed replay.
- Cache trusted artifact loading with Streamlit resource caching. The cache key
  binds the selected model, configuration, final artifact/metadata, and manifest
  files; cache hits reuse the loaded model without rerunning its loader.
- Render the four-model selector, uploader, preview, result, native score, model details, latency, errors, and disclaimer.
- Present saved final-test recall/F1/count separately from historical development
  validation results. Retain original artifact lifecycle fields and establish
  evaluation completion through the separate completion record.
- Own presentation and evidence checks; delegate trusted loading to `artifacts.py`
  and prediction to `inference.py`. Missing or mismatched inputs fail without a
  demo-artifact or alternative-model fallback.

## 6. Training design

### 6.1 Validation before splitting

The pipeline builds an image manifest first. It retains canonical patient ID and SHA-256 as auditable source fields, then assigns one `leakage_group_id` to every connected component formed by either same-patient or exact-duplicate relationships. A duplicate spanning two patient IDs therefore merges those patient components instead of being allowed to cross a split or fold.

### 6.2 Fixed partitions

- Training: approximately 70%, used for fitting and five-fold leakage-component-grouped stratified cross-validation.
- Validation: approximately 15%, used only where the locked protocol calls for validation comparison (including CNN backbone selection); native baseline decision rules are not optimized on it.
- Test: 15%, opened only after the experiment protocol is frozen.

The manifest, not an in-memory random split, is the source of truth for every model. Exact cell-level ratios are secondary to patient isolation and duplicate containment.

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

### 6.4 Model pipelines and selection protocols

| Model | Learned preprocessing | Locked development protocol |
|---|---|---|
| Gaussian Naive Bayes | Fold-local StandardScaler; no PCA | exhaustive seven-value `var_smoothing` search |
| Random Forest | None; no PCA | seeded 30-candidate randomized search over the locked forest space |
| SVM | Fold-local StandardScaler; no PCA | exhaustive 21-candidate LinearSVC/RBF-SVC grid; probability estimation disabled |
| CNN | Official pretrained-weight normalization | training-only hardware feasibility, then locked EfficientNetB0/ResNet50 validation protocol if both are feasible |

All classical searches reuse the same five leakage-component-grouped folds and seed 42. The CNN candidates use the fixed leakage-safe partitions and seeds 42, 43, and 44 for comparison, then seed 42 for the final artifact. Full authority for these protocols is `docs/specifications/modeling-direction.md`; executable settings belong in `configs/pipeline.json` as they are migrated.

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

The dashboard exposes each of the four model families. Metadata must clearly distinguish training cross-validation, validation, and final test metrics.

## 7. Inference sequence

1. Streamlit starts, validates configuration, and renders the four known model
   choices without loading their artifacts.
2. The user chooses a model and uploads an image.
3. The UI checks byte-size and extension limits, then shared decoding applies EXIF
   orientation and RGB conversion before displaying the preview.
4. When the user clicks Run prediction, the dashboard authenticates saved final-test
   evidence against the selected final artifact/metadata and current configuration.
   This happens on every request, before any model-cache lookup.
5. The dashboard hashes the files governing the selected model's trust and checks
   the resource cache. A cache miss invokes the allowlisted trusted loader, which
   verifies artifact provenance, dataset identity, lifecycle, and feature/transform
   compatibility. A cache hit reuses the loaded model object.
6. `inference.py` applies the selected model-family preprocessing path to the
   current image: classical 64 by 64 padding/resize plus HOG/LBP/HSV, or CNN
   128 by 128 padding/resize plus normalization.
7. The adapter computes a fresh native class decision and uncalibrated score for
   the current image using the loaded model.
8. The UI shows the prediction, score, elapsed time, saved final-test recall/F1 and
   image count, historical development validation metrics, and disclaimer. It
   reports verified replay and the absence of bootstrap confidence intervals;
   it does not rerun final-test evaluation or replay.

## 8. Artifact contract

Each classical model directory contains:

```text
pipeline.joblib
metadata.json
```

The CNN model directory contains:

```text
weights.pt
metadata.json
```

Minimum metadata fields:

```json
{
  "schema_version": 1,
  "artifact_type": "sklearn_pipeline_joblib",
  "model_key": "svm",
  "display_name": "Support Vector Machine",
  "classes": ["Uninfected", "Parasitized"],
  "positive_class": "Parasitized",
  "feature_fingerprint": "sha256:...",
  "expected_feature_count": 1838,
  "split_fingerprint": "sha256:...",
  "score_type": "decision_margin",
  "decision_boundary": 0.0,
  "hyperparameters": {},
  "validation_metrics": {},
  "test_metrics": {},
  "package_versions": {},
  "trained_at_utc": "..."
}
```

CNN metadata replaces the classical feature fields with the approved backbone/head identity, official weight identifier, deterministic transform fingerprint, and tensor shape. Metadata can select only predefined loader behavior; it may never name an arbitrary Python import or executable object.

## 9. Safety and failure handling

- Display `For educational and research use only — not a medical diagnosis` on every result screen.
- Use a conservative upload-size limit and decode images in memory.
- Reject unsupported modes after converting safe standard modes to RGB.
- Describe outputs as uncalibrated model scores, never confidence or diagnostic probability, and do not compare native score magnitudes across model families.
- If metadata is missing or incompatible, disable that model and explain how to retrain it.
- Log technical details locally while showing concise, non-sensitive errors to the user.
- Do not send images, predictions, or metrics to external services.

## 10. Testing strategy

- **Unit tests:** label mapping, image validation, deterministic feature dimension, histogram normalization, registry allowlist, metadata validation, and metric calculations.
- **Integration tests:** tiny fixture dataset through manifest, split, feature extraction, training, save/load, and inference.
- **Regression tests:** fixed fixture images reproduce the classical feature fingerprint and CNN transform fingerprint with the pinned environment.
- **UI smoke tests:** app starts, all four model choices render, valid upload predicts, and invalid upload shows an error.
- **Data assertions:** no patient or row overlaps between splits, all duplicate groups stay together, and positive-class encoding remains `Parasitized = 1`.

## 11. Reproducibility and operations

- Target Python 3.11.
- Install from pinned requirements in a project-local virtual environment.
- Store all paths relative to the repository root.
- Keep raw data, processed arrays, and model binaries out of Git.
- Save human-readable metadata and results to Git where file size permits.
- Train through command-line modules and launch the UI with `streamlit run app/streamlit_app.py`.
- Record the machine and timing information in the final experiment report.

The final evaluator keeps its preflight label-blind: it authenticates the prepared
contract, completed ledger, configuration, and all four artifact pairs without
parsing the manifest. Explicit approval binds the exact preflight checksum. An
exclusive local output-directory reservation occurs before label access; all
subsequent openings are refused. After authorization, manifest/split fingerprints,
leakage disjointness, fit/test membership, and source image bytes are authenticated.
The evaluator reuses canonical inference adapters, writes each prediction durably,
and derives descriptive metrics from that single fixed set. A separately reserved
fresh-process replay compares saved predictions using the identical protocol and
does not produce a new model selection or evaluation table.
