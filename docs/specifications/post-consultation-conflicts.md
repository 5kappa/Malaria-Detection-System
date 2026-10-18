# Post-Consultation Conflict Inventory

Status: Migration in progress  
Created: 2026-10-12  
Primary decision authority: `docs/specifications/modeling-direction.md`

## Purpose

This file records repository assumptions that were established before the
capstone-adviser consultation and conflict with the accepted modeling
direction. It is a migration guardrail, not the implementation checklist;
`docs/specifications/post-consultation-roadmap.md` defines the work order.

## Conflict inventory

| Area | Legacy repository assumption | Accepted post-consultation direction | Migration impact |
|---|---|---|---|
| Modeling authority | `README.md` describes `configs/pipeline.json` as the single source of truth. | `docs/specifications/modeling-direction.md` supersedes conflicting modeling content while executable contracts are migrated. | Keep the tracked decision record authoritative and align executable configuration with it in small, tested slices. |
| Model lineup | Five classical models: Logistic Regression, Decision Tree, k-NN, GNB, and Random Forest. | Four model families: GNB, Random Forest, one grouped-CV-selected SVM configuration, and one validation-selected transfer-learned CNN. | Update requirements, architecture, configuration allowlists, validators, tests, reports, artifacts, and dashboard order. |
| Source isolation | The executable split groups by SHA-256 duplicate hash, while older prose treats patient IDs as merely preferable if available. | Merge canonical-patient and exact-duplicate relationships into `leakage_group_id`, then preserve each component across splits and CV folds. Patient ID is not an input feature. | Add official mapping ingestion, canonicalization, grouping-component logic, patient-stratified split validation, and tests. |
| Cross-validation | Ordinary `StratifiedKFold`. | `StratifiedGroupKFold` using the merged patient/duplicate `leakage_group_id` where cross-validation is required. | Update configuration values, validation rules, training APIs, and leakage tests. |
| Classical preprocessing | One generic 64 by 64 RGB preprocessing contract used direct aspect-ratio-changing resize. | Preserve aspect ratio by centering each image on a square black canvas, then resize to 64 by 64 RGB with bilinear interpolation for the locked HOG/LBP/HSV feature vector. | Replace the direct-warp contract, bump the configuration version, invalidate preprocessing-dependent caches and artifacts, and retain a separate classical branch. |
| Classical features | Configuration predates the locked foreground-only global LBP/HSV rules and the final 1,838-value baseline contract. | HOG 1,764 plus global LBP 26 plus global HSV 48, with the locked parameters and foreground rules in the decision record. | Update feature configuration, fingerprinting, cache invalidation, extraction code, and dimensionality tests. |
| Scaling | The old five-model pipeline has model-specific scaling/PCA assumptions for classifiers that are no longer approved. | Standardize the baseline vector inside folds for SVM and GNB; do not scale Random Forest; PCA is not part of the locked baseline. | Replace the old pipeline matrix and remove obsolete PCA/model combinations from baseline configuration and tests. |
| SVM | No SVM model or artifact exists in the executable configuration. | Search locked LinearSVC and RBF-SVC grids with five-fold grouped CV, select one configuration by recall/F1/variability, and keep probability estimation disabled. | Add configuration schema, pipelines, metrics, selection logic, artifact handling, inference margins, and tests. |
| Search method | Project-wide `RandomizedSearchCV` with legacy model grids and ordinary stratification. | Use model-specific searches on the same leakage-component-grouped folds: seven exhaustive GNB candidates (35 fits), 30 seeded Random Forest candidates (150 fits), and the 21-candidate exhaustive SVM grid (105 fits), all with the locked recall-first ordering. | Replace the global search assumption with model-specific protocols, reproducible sampled candidates, grouped folds, and selection tests. |
| CNN | No deep-learning model, tensor pipeline, augmentation, training stages, or dependency contract exists. | Transfer learning with EfficientNetB0 and ResNet50 as candidates; select one final CNN using the locked PyTorch/Torchvision protocol. | Add CNN configuration, tensor data path, training/checkpoint code, repeated-seed comparison, hardware report fields, dependencies, and tests. |
| CNN preprocessing | The only executable image output is 64 by 64 RGB. | CNN input is 128 by 128 RGB using aspect-preserving square black padding, bilinear resize, and the selected official weight normalization. | Add a separate CNN transform branch reused exactly by training and inference. |
| Augmentation | No augmentation contract exists. | Apply training-only horizontal/vertical flips and 90-degree rotations to the CNN. Classical models receive no augmented copies. | Add deterministic seeded training transforms and tests proving validation, test, and inference are never augmented. |
| CNN output | No CNN output contract exists. | One raw logit, `BCEWithLogitsLoss` for training, sigmoid for the displayed Parasitized model score, and a binary class decision. | Add typed tensor output conversion and parity tests between evaluation and inference. |
| Artifact format | Every classifier is required to use `pipeline.joblib`. | Classical models use trusted `pipeline.joblib`; the CNN uses a trusted weights-only `weights.pt` state dictionary plus versioned metadata. | Introduce an artifact-type field and an allowlisted model-key-to-loader registry. Never accept arbitrary imports or user-uploaded artifacts. |
| Offline CNN loading | No pretrained-weight/offline reconstruction rule exists. | The dashboard reconstructs only the selected approved backbone without a network download and loads the complete local state dictionary on CPU. | Store backbone/head identity and transformation metadata, and test inference with networking unavailable. |
| Inference API | Legacy prose assumes every model supports `predict` and `predict_proba`. | Return a framework-independent result containing label, native score, score type, threshold or boundary, latency, and compatible metadata. SVM supplies a decision margin rather than a probability. | Replace the universal `predict_proba` assumption with allowlisted adapters and a typed common result. |
| Dashboard result | Legacy requirements request both class probabilities. | Show selected model, predicted class, and native model score; place score semantics, boundary, recall/F1 context, latency, and configuration identity in expandable `Model details`. Never call an uncalibrated score confidence or diagnostic probability. | Update UI fields, wording, configuration, acceptance criteria, and tests. |
| Dashboard interaction | Some recent discussion considered showing all four decisions at once. | The accepted interaction is one model selector and one selected-model inference per upload. Switching models reruns inference. There is no voting or ensemble output. | Retain the selector structure but migrate it to the four approved model keys and new inference-result contract. |
| Performance versus prediction | Older UI requirements blur probabilities and held-out metrics. | Recall and F1 are dataset-level evaluation metrics; the native score and predicted class apply to one uploaded image. | Separate fixed evaluation context from per-image output in the UI and tests. |
| Thresholds and calibration | Current configuration has one global probability-like threshold contract that cannot describe an uncalibrated SVM decision margin. | Use native baseline decisions without optimization: CNN sigmoid score at least `0.5`, SVM margin at least `0`, and ordinary GNB/RF `predict` behavior. Scores remain uncalibrated; precision-recall curves are descriptive only. | Encode score-type-specific boundaries, metadata, inference behavior, and tests without using the held-out test set for threshold selection. |
| Statistical framing | The learning plan assumes a formal hypothesis, while the capstone does not require one and no significance-test protocol has been approved. | Use the research question plus recall/F1 comparison as required evidence. Only if time remains after ablation, add patient-cluster bootstrap confidence intervals; do not claim statistical significance without a separately specified formal test. | Update report language and evaluation configuration so confidence intervals, if enabled, resample canonical patients rather than individual cells. |
| Optional feature ablation | The executable configuration has no bounded post-baseline feature-study contract. | Give GNB, Random Forest, and SVM the same baseline, advance one classical classifier by the locked training-only grouped-CV rule, and independently test the 2 by 2 spatial LBP/HSV, 11-value morphology, and 15-value masked-GLCM additions only with that classifier. Apply the locked retention rule and test at most one all-retained combination. | Add the baseline advancement rule, optional feature-set configuration, dimensionality tests, foreground-mask reuse, masked-GLCM tests, paired-fold comparison, and experiment provenance only after the baseline pipeline is complete. |
| Model loading/cache | Existing design assumes one joblib loader. | Cache the selected trusted artifact by path and fingerprint; dispatch through the allowlisted artifact registry and fail clearly without silently trying another model. | Update artifact discovery, cache invalidation, failure handling, and integration tests. |
| Dependencies | `requirements.txt` contains no PyTorch/Torchvision or AMD training backend. | PyTorch/Torchvision are selected; exact DirectML-compatible versions and batch size await the RX 6600 feasibility check. CPU inference remains mandatory. | Pin versions only after the hardware check, then extend environment reporting and reproducibility metadata. |
| Documentation and tests | `README.md`, `prd.md`, `architecture.md`, `tasks.md`, learning plans, configuration tests, and acceptance criteria describe the legacy system. | The accepted decisions are consolidated in the modeling direction and handoff documents during planning. | Perform a deliberate repository-wide migration after planning, with failing tests first and no partial mixed contract. |

## Items that remain compatible

The following legacy principles remain valid and should be preserved during
migration:

- local training/inference and trusted local artifacts;
- educational and research use only, with no clinical-diagnosis claim;
- one segmented cell image as the classification and prediction unit;
- `Parasitized` as positive label `1`;
- fixed 70/15/15 partitions and held-out-test isolation;
- recall as the primary performance metric and F1 as secondary;
- deterministic manifests, fingerprints, version recording, and cache
  invalidation;
- identical model-specific transformations in offline evaluation and dashboard
  inference;
- Streamlit contains presentation logic and delegates inference to a separate
  framework-independent service;
- measurement rather than assumption for training time, inference latency, and
  artifact size.

## Deferred migration rule

Do not repair the conflicts in this file piecemeal while experimental planning
is still in progress. Once the remaining decisions are locked, convert this
inventory into an ordered migration plan, update tests and contracts in small
reviewable slices, and remove a conflict only after the corresponding
documentation, configuration, implementation, and tests agree.
