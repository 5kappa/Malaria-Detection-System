# File Map

Read this file only when locating a component or creating, deleting, or moving
files. Update it after structural changes.

## Agent and project memory

- `AGENTS.md`: repository entry point, core rules, and conditional-context
  routing.
- `docs/agent-instructions/learning-workflow.md`: teaching and experiment
  procedure.
- `docs/agent-instructions/ml-safety.md`: experimental-validity, artifact,
  privacy, and medical-language rules.
- `docs/agent-instructions/file-map.md`: this structural map.
- `docs/project-overview.md`: stable, concise project identity and authority
  map.
- `docs/project-handoff.md`: current state and immediate next slice.
- `docs/quality/manual-qa.md`: shared milestone verification guidance.
- `learning/plan.md`: optional private learning outcomes and current focus.
- `learning/knowledge-graph.md`: optional private demonstrated-learning record.

## Shared specifications and planning

- `prd.md`: product requirements and acceptance criteria.
- `architecture.md`: component boundaries and end-to-end data flow.
- `docs/specifications/modeling-direction.md`: adviser-approved model lineup,
  selection protocols, staged feature study, and deferred decisions.
- `docs/specifications/post-consultation-roadmap.md`: single shared phase
  roadmap, progress, gates, and next migration slice.
- `docs/specifications/post-consultation-conflicts.md`: legacy assumptions that
  must not be reintroduced during migration.
- `tasks.md`: granular implementation checklist.
- `legacy/pre-consultation/README.md`: historical baseline access through
  shared commit `72f4d56`.

## Runtime structure

- `configs/pipeline.json`: executable configuration contracts.
- `src/malaria_detection/config.py`: configuration loading and validation.
- `src/malaria_detection/data.py`: recursive image discovery and Pillow-based
  readability, dimension, color-mode, official mapping, checksum, and connected
  leakage-identity validation.
- `src/malaria_detection/preprocessing.py`: shared deterministic image decoding;
  shared aspect-preserving centered black-padding and bilinear-resize geometry;
  the 64 by 64 RGB classical path and exact-black foreground-mask rule; and the
  128 by 128 CNN path returning a contiguous normalized CHW float32 array for
  either approved Torchvision weight identifier, plus NCHW batch stacking that
  delegates every image to that canonical one-image transform.
- `src/malaria_detection/features.py`: deterministic locked HOG, global
  uniform-LBP, and per-channel HSV extractors for canonical 64 by 64 classical
  images, including shared foreground-mask delegation, empty-mask handling,
  output-shape checks, and finite-value checks; plus their fixed-order
  contiguous 1,838-value composition boundary.
- `src/malaria_detection/feature_extraction.py`: manifest-authenticated,
  checksum- and dimension-verified batch extraction in exact manifest order,
  with preflight output/input alias protection, injectable progress reporting,
  and a command-line path into the atomic feature-cache writer.
- `src/malaria_detection/feature_cache.py`: deterministic preprocessing/feature
  and immutable-manifest source fingerprints; their composite cache key; and
  fail-closed NPZ/JSON cache writing and loading with stable manifest record
  IDs, exact expected-manifest row binding, a content fingerprint, labels,
  schema versions, dimensions, and finite-value validation.
- `src/malaria_detection/registry.py`: closed construction registry for fresh,
  unfitted classical pipelines: fold-scaled Gaussian Naive Bayes, unscaled
  seeded Random Forest, and fold-scaled configured LinearSVC/RBF-SVC branches.
- `src/malaria_detection/classical_search.py`: deterministic 7/30/21 grouped-CV
  search execution and resume support; authenticated complete-evidence loading;
  and fail-closed SVM selection under the locked recall/F1/variability, branch,
  and canonical-parameter ordering.
- `src/malaria_detection/classical_selection_benchmark.py`: authenticated,
  training-only latency and serialized-size benchmarking for candidates that
  remain tied after grouped-CV metrics.
- `src/malaria_detection/manifest.py`: deterministic leakage-component split,
  manifest/sidecar generation, fingerprints, and disjointness checks.
- `src/malaria_detection/environment_report.py`: Python/package version report
  and command-line entry point.
- `src/malaria_detection/foreground_mask_audit.py`: reproducible training-only
  foreground-mask audit driver and JSON evidence writer.
- `src/malaria_detection/cnn_geometry_audit.py`: reproducible training-only
  source-dimension, aspect-ratio, and CNN-padding audit driver.
- `app/`: planned Streamlit presentation layer.
- `tests/test_config.py`: configuration-contract tests.
- `tests/test_data.py`: synthetic discovery and image-validation tests.
- `tests/test_preprocessing.py`: synthetic shared image-decoding, classical and
  CNN preprocessing, batch/single-image parity, canonical-transform delegation,
  weight-normalization, and foreground-mask contract tests.
- `tests/test_features.py`: synthetic locked-parameter, dimensionality,
  finiteness, repeatability, foreground-mask delegation, empty-mask, and
  histogram-normalization tests for the three baseline feature extractors and
  their composed-vector order, boundaries, and validation contract.
- `tests/test_feature_extraction.py`: synthetic manifest authentication,
  row-order, progress, source-checksum, path-safety, and cache-integration tests
  for classical batch extraction.
- `tests/test_feature_cache.py`: synthetic feature/source fingerprint,
  composite-key, cache round-trip, stable row-identity, stale-cache, tampered
  metadata/archive, reordered-manifest, canonical-path, and invalid-row-contract
  tests.
- `tests/test_registry.py`: exact classical allowlist, pipeline structure,
  configuration routing, fresh-estimator, and unknown-key/branch tests.
- `tests/test_classical_search.py`: locked candidate enumeration, grouped-fold
  execution/resume, evidence authentication, SVM selection-policy, and reviewed
  immutable decision-record tests.
- `tests/test_classical_selection_benchmark.py`: synthetic proof that the
  selection benchmark fits and times training rows only.
- `tests/test_manifest.py`: synthetic manifest, fingerprint, grouped-split, and
  partition-disjointness tests.
- `tests/test_environment_report.py`: environment-report tests.
- `tests/test_foreground_mask_audit.py`: synthetic proof that foreground-mask
  auditing opens training images only and records stable evidence.
- `tests/test_cnn_geometry_audit.py`: synthetic proof that CNN geometry auditing
  authenticates the frozen identities before access and opens training images
  only.
- `notebooks/`: exploration only; production logic belongs in `src/`.

## Local and generated paths

- `data/raw/`: immutable local source data; excluded from Git.
- `data/interim/dataset_manifest.csv`: ignored generated source-of-truth image
  identities and fixed partition assignments.
- `data/interim/dataset_manifest.json`: ignored generated audit summary,
  official-mapping fingerprints, and manifest/split fingerprints.
- `data/processed/features.npz`: ignored generated feature matrix, binary
  labels, and stable manifest record IDs.
- `data/processed/feature_metadata.json`: ignored generated schema,
  feature/source/content fingerprints, composite cache-key, dimension, and
  creation-time metadata.
- `models/`: trusted locally generated model artifacts and metadata.
- `reports/environment.json`: tracked reference environment report.
- `reports/environment.*.json`: ignored workstation-specific reports.
- `reports/foreground_mask_audit.json`: tracked reproducible evidence from the
  sealed-manifest training-only foreground-mask audit.
- `reports/cnn_geometry_audit.json`: tracked reproducible evidence from the
  sealed-manifest training-only CNN source-geometry and padding audit.
- `reports/experiments/`: reviewed immutable experiment evidence and companion
  checksums, including the authenticated classical-search snapshot and frozen
  SVM selection record; mutable checkpoints remain under ignored generated-data
  paths.
- `reports/figures/`: generated evaluation figures.

