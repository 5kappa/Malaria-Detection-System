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
- `docs/dataset-card.md`: local dataset provenance/composition, patient-isolated
  partitions, identity fingerprints, intended use, and evidence limitations.
- `docs/model-cards.md`: four frozen model cards, development/final evidence
  separation, decision rules, final metrics/confusion counts, and limitations.
- `docs/methodology.md`: Mermaid study and dashboard flows, leakage boundaries,
  freeze/evaluation/replay sequencing, and evidence checks before cache access.
- `docs/comparison-figures.md`: final-comparison export commands, source binding,
  provenance, visual-check status, and interpretation limits.
- `docs/release-evidence.md`: release accounting/checksum results, local archive
  input index, evidence-preservation rules, and pending finalization.
- `docs/quality/phase11-release-archive-2026-11-25.md`: accepted commit, archive
  and secondary-copy identities, review evidence, restore scope, and closeout.
- `src/malaria_detection/reporting/comparison_figures.py`: checksum-pinned aggregate-only
  PNG/SVG charts, plotted-value CSV, and output/environment provenance; no
  model/image/per-image-evidence loading or inference.
- `tests/test_comparison_figures.py`: aggregate-only export/data/hash checks and
  changed-source rejection before output creation.
- `docs/project-handoff.md`: current state and immediate next slice.
- `docs/quality/manual-qa.md`: shared milestone verification guidance.
- `docs/quality/phase11-manual-qa-2026-11-24.md`: user-reported interactive QA,
  displayed evidence, additional held-out-image access disclosure, user-reported
  offline cold-start/fresh-environment results, independently checked dependency
  identities, and remaining verification limits. Per-image
  detail remains in ignored local `reports/experiments/phase11_manual_qa/` notes.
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

Implementation groups are `dataset/`, `classical/`, `cnn/`, `finalization/`, and
`reporting/`. Shared modules remain at the package root. The ten CLI forwarders
and the five commands that now use subpackage paths are listed in
`docs/quality/source-refactoring-2026-12-05.md`; internal imports target the
implementations. All original filenames are retained.

- `tests/test_source_identity.py`: recursive, deterministic, raw-byte source
  identity regression tests for classical search, CNN stability, and final refit.
- `tests/test_reporting_entrypoints.py`: package-anchored project-root discovery
  for figure and bootstrap commands, verified without executing real analyses.
- `tests/test_cli_compatibility.py`: preserved old CLI names delegate to relocated
  implementations without changing arguments or executing real workflows.
- `docs/quality/source-refactoring-2026-12-05.md`: bounded compatibility inventory
  and verification sequence for the post-release source package moves.

- `configs/pipeline.json`: executable configuration contracts.
- `configs/patient_bootstrap.json`: separately frozen post-evaluation descriptive
  resampling settings; does not change the historical pipeline configuration.
- `docs/specifications/patient-cluster-bootstrap.md`: estimand, cohort choice,
  interval rules, authentication, reproduction and interpretation limits.
- `src/malaria_detection/reporting/patient_bootstrap.py`: authenticates saved final
  predictions and manifest membership, reproduces observed metrics, then computes
  fixed-prediction patient-cluster intervals without models or raw images.
- `tests/test_patient_bootstrap.py`: synthetic multiplicity/explicit-copy metric
  parity, undefined metrics, deterministic draws, immutable derived publication,
  evidence/metric tampering and ambiguous grouping rejection.
- `reports/experiments/patient_bootstrap/`: ignored derived run records, executed
  source snapshots and aggregate replicate CSV; preserves original evaluation.
- `reports/experiments/phase10_patient_bootstrap_2026-12-04.json` and `.md`:
  reviewable aggregate derived results and interpretation; no patient/cell IDs.
- `src/malaria_detection/config.py`: configuration loading and validation.
- `src/malaria_detection/dataset/data.py`: recursive image discovery and Pillow-based
  readability, dimension, color-mode, official mapping, checksum, and connected
  leakage-identity validation.
- `src/malaria_detection/preprocessing.py`: shared deterministic image decoding;
  shared aspect-preserving centered black-padding and bilinear-resize geometry;
  the 64 by 64 RGB classical path and exact-black foreground-mask rule; the
  augmentation-free 128 by 128 CNN validation/test/inference path; and separate
  seeded training-only horizontal/vertical flips and quarter-turn rotations
  applied before weight normalization, with contiguous NCHW batch adapters.
- `src/malaria_detection/classical/features.py`: deterministic locked HOG, global
  uniform-LBP, and per-channel HSV extractors for canonical 64 by 64 classical
  images, including shared foreground-mask delegation, empty-mask handling,
  output-shape checks, and finite-value checks; plus their fixed-order
  contiguous 1,838-value composition boundary.
- `src/malaria_detection/classical/feature_extraction.py`: manifest-authenticated,
  checksum- and dimension-verified batch extraction in exact manifest order,
  with preflight output/input alias protection, injectable progress reporting,
  and a command-line path into the atomic feature-cache writer.
- `src/malaria_detection/classical/feature_cache.py`: deterministic preprocessing/feature
  and immutable-manifest source fingerprints; their composite cache key; and
  fail-closed NPZ/JSON cache writing and loading with stable manifest record
  IDs, exact expected-manifest row binding, a content fingerprint, labels,
  schema versions, dimensions, and finite-value validation.
- `src/malaria_detection/classical/registry.py`: closed construction registry for fresh,
  unfitted classical pipelines: fold-scaled Gaussian Naive Bayes, unscaled
  seeded Random Forest, and fold-scaled configured LinearSVC/RBF-SVC branches.
- `src/malaria_detection/classical/classical_search.py`: deterministic 7/30/21 grouped-CV
  search execution and resume support; authenticated complete-evidence loading;
  and fail-closed SVM selection under the locked recall/F1/variability, branch,
  and canonical-parameter ordering.
- `src/malaria_detection/classical/classical_selection_benchmark.py`: authenticated,
  training-only latency and serialized-size benchmarking for candidates that
  remain tied after grouped-CV metrics.
- `src/malaria_detection/dataset/manifest.py`: deterministic leakage-component split,
  manifest/sidecar generation, fingerprints, and disjointness checks.
- `src/malaria_detection/reporting/environment_report.py`: Python/package version report
  and command-line entry point.
- `src/malaria_detection/reporting/foreground_mask_audit.py`: reproducible training-only
  foreground-mask audit driver and JSON evidence writer.
- `src/malaria_detection/reporting/cnn_geometry_audit.py`: reproducible training-only
  source-dimension, aspect-ratio, and CNN-padding audit driver.
- `src/malaria_detection/cnn/cnn_data.py`: authenticated, partition-restricted
  PyTorch datasets and deterministic single-process training/validation loaders,
  plus a seeded final-refit loader that applies training augmentation to the
  combined train-plus-validation rows while excluding test rows.
- `src/malaria_detection/cnn/cnn_training.py`: one-logit two-stage training,
  validation-BCE early stopping, best-checkpoint restoration, and epoch progress,
  plus the separate fixed 7/20 final-refit path with no validation selection.
- `src/malaria_detection/finalization/final_refit.py`: metadata-only final-refit planning that
  preserves manifest order, selects training plus validation rows, fingerprints
  their membership, aligns the classical feature cache to that test-free fit
  order, builds fresh frozen-candidate classical pipelines for the combined fit
  rows, and fails closed if a fit collection contains test, excluded, unknown,
  duplicate, missing-cache, or incomplete partition rows.
- `src/malaria_detection/finalization/final_refit_runner.py`: Phase 10 command boundary with
  an authentication-only preflight for dataset/split identity, frozen classical
  selection, reviewed seed-42 CNN input, feature-cache presence, fixed protocol,
  and empty final-output paths, plus explicit `--run`/`--resume` orchestration
  for classical refitting, resumable DirectML CNN training, trusted final
  publication, interrupted-publication recovery, completed-ledger checksum
  verification, reload validation, and pending-test completion.
- `src/malaria_detection/finalization/final_refit_checkpoint.py`: SHA-authenticated,
  identity-bound epoch checkpoints and an atomic progress ledger that preserves
  model, optimizer, stage, history, Torch, shuffle, and augmentation state.
- `src/malaria_detection/finalization/final_refit_training.py`: resume-aware fixed 7/20 CNN
  stage orchestration with a fresh Stage-2 optimizer and no validation-driven
  selection.
- `src/malaria_detection/cnn/cnn_stability_runner.py`: DirectML preflight and
  resumable seeds-42/43/44 stability evidence with weights-only checkpoints.
- `src/malaria_detection/artifacts.py`: trusted artifact-pair discovery under
  the fixed local models directory plus pre-deserialization authentication of
  metadata routing identity, class order, native score semantics, and
  explicit development-demo/training-only lifecycle provenance plus recomputed
  artifact checksum, classical feature, and persisted
  split-assignment compatibility; it also loads and runtime-validates the
  fitted Gaussian Naive Bayes, unscaled Random Forest, and frozen RBF SVM
  joblib families and reconstructs the allowlisted CNN from a strictly loaded,
  finite weights-only state dictionary without pretrained downloads.
- `src/malaria_detection/artifact_publication.py`: fail-closed publication of
  all four development-demo artifacts. It authenticates manifest, split,
  feature cache, frozen classical selection, and reviewed seed-42 CNN evidence;
  fits the three frozen classical winners on training rows only; validates the
  CNN state dictionary against the offline architecture; refuses overwrite;
  stages outputs; commits each artifact before metadata; and freshly reloads
  every pair.
- `src/malaria_detection/inference.py`: framework-independent single-image
  result contract; canonical classical preprocessing/feature dispatch with
  native probability or decision-margin score semantics; and canonical CNN
  preprocessing, one-logit inference, exactly-once sigmoid conversion, and the
  inclusive frozen `0.5` boundary.
- `app/streamlit_app.py`: Streamlit presentation layer with the configured
  one-model selector, early upload size/extension/decoding validation, image
  preview, content-aware artifact cache invalidation, selected-model-only
  final-refit loading and inference, native uncalibrated score display,
  historical development validation evidence, model-specific feature/transform
  and whole-config identities, authenticated artifact role and training scope,
  historical lifecycle labels, and educational disclaimer. Final-test recall,
  F1, and count come from checksum-pinned completion evidence bound to the
  selected artifact/metadata, configuration, dataset identities, and completed
  replay; requests recheck evidence before using cached models.
- `tests/test_config.py`: configuration-contract tests.
- `tests/test_data.py`: synthetic discovery and image-validation tests.
- `tests/test_preprocessing.py`: synthetic shared image-decoding, classical and
  CNN preprocessing, batch/single-image parity, seeded augmentation,
  augmentation isolation, weight-normalization, and foreground-mask tests.
- `tests/test_cnn_data.py`, `tests/test_cnn_training.py`, and
  `tests/test_cnn_stability_runner.py`: authenticated loader isolation,
  two-stage stopping/restoration, progress, stability summary, and resumable
  checkpoint-integrity tests, including report-publication failure recovery.
- `tests/test_final_refit.py`: synthetic final-refit plan tests proving ordered
  train-plus-validation selection and fail-closed rejection of test leakage,
  duplicate IDs, and incomplete partition inputs.
- `tests/test_final_refit_runner.py`: synthetic proof that Phase 10 preflight
  authenticates inputs without training/test access and refuses existing final
  outputs, plus interrupted-publication recovery, completed-artifact checksum
  enforcement, and mocked end-to-end run/publication/recovery-ledger completion.
- `src/malaria_detection/finalization/final_evaluation_runner.py`: label-blind final preflight,
  checksum-bound explicit opening authorization, exclusive one-attempt reservation,
  source/environment evidence, immutable primary reports, and once-only
  fresh-process saved-prediction comparison.
- `src/malaria_detection/finalization/final_evaluation.py`: post-authorization manifest/split
  and test-ID authentication, trusted final-model loading, canonical native
  inference, per-row durable prediction evidence, fixed-score metrics/ROC data,
  and synthetic-only repeated latency measurement.
- `reports/experiments/phase10_final_evaluation_contract.json`: prepared label-free
  refit counts, dataset/membership fingerprints, all four artifact/metadata pins,
  and fixed evaluation/replay rules; opening still requires explicit authorization.
- `reports/experiments/phase10_final_evaluation_preflight.json`: guarded real
  readiness evidence binding the prepared contract, source, environment, artifacts,
  and manifest metadata/statistics; records verification without opening test data.
- `reports/experiments/phase10_final_evaluation_completion.json`: aggregate final
  metrics and provenance linking checksum-verified local primary/replay evidence,
  with explicit optional-bootstrap deferral and no per-image labels or paths.
- `tests/test_final_evaluation_runner.py`, `tests/test_final_evaluation.py`:
  synthetic authentication, opening-order, stale-approval, interruption, race,
  second-opening refusal, membership, metric, and fresh-process replay checks.
- `tests/test_final_refit_checkpoint.py` and
  `tests/test_final_refit_training.py`: authenticated checkpoint publication,
  crash-safe ledger switching, completion cleanup, exact stage resumption, and
  no-retraining recovery from a completed Stage-2 checkpoint.
- `tests/test_artifacts.py`: trusted artifact-path discovery, allowlist,
  incomplete-pair, directory-containment, malformed-metadata, and exact
  artifact/metadata/feature/split-identity tests plus fitted Gaussian Naive
  Bayes, unscaled Random Forest, frozen-candidate RBF SVM joblib, and synthetic
  offline CNN reconstruction tests.
- `tests/test_artifact_publication.py`: reviewed-checkpoint authentication,
  development-lifecycle enforcement, classical training-row isolation,
  artifact-before-metadata commit ordering, overwrite refusal, and
  temporary-file cleanup tests for development publication, plus final
  classical-lineup staging and weights-only CNN final publication.
- `tests/test_inference.py`: classical and CNN single-image preprocessing
  delegation, native positive-class probability and decision-margin semantics,
  exactly-once sigmoid conversion, inclusive boundary behavior, result
  contracts, and invalid transform/output/score tests.
- `tests/test_streamlit_app.py`: upload-validation ordering,
  selected-model-only loading, classical/CNN adapter dispatch,
  historical development and final-evidence metric routing, selected-final-pair
  checksum binding, changed/incomplete evidence rejection before cache access,
  family-specific compatibility identity,
  content-derived config/artifact/metadata cache invalidation, native-score
  result rendering, no-fallback error rendering, and headless dashboard smoke
  tests.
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
- `notebooks/01_exploratory_data_analysis.ipynb`: compact retrospective EDA
  using manifest-wide integrity summaries and training-only image exploration;
  production logic remains in `src/`.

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
  SVM selection record. The Phase 6 CNN stability review authenticates its raw
  report and local seed checkpoints; `.pt` model binaries and mutable
  checkpoints remain ignored.
- `reports/figures/`: ignored generated evaluation figures; the Phase 11 final
  comparison subdirectory contains PNG/SVG exports, source-value CSV, and
  provenance for later archival.
- `reports/archives/`: ignored local release archives, manifests, restore notes,
  checksums, and verification/review sidecars. Never stage these local assets.

