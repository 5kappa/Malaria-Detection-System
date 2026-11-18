# Project Handoff

Last updated: 2026-11-18

Read this file for the current project state and immediate next action. Stable
scope belongs in `docs/project-overview.md`; detailed decisions belong in the
tracked specifications; phase history and gates belong in the roadmap.

## Current position

- Active branch: `codex/phase6-cnn-stability`, synchronized with origin at
  `43933d7` before the checkpoint-publication hardening fix.
- Latest committed implementation baseline: `43933d7` (`feat: complete phase 6
  cnn stability study`).
- Latest measured full suite: 1,927 passed with two recorded scikit-learn SVC
  deprecation warnings in 32.18 seconds on 2026-11-18 after completing Phase 7
  development publication and four-model dashboard verification. Ruff passes
  across `src`, `tests`, and `app`.
- The post-consultation Phase 1 contract migration is complete.
- Completed slices cover the four-model identity contract, leakage-safe outer
  grouping, five-fold `StratifiedGroupKFold` using merged
  `leakage_group_id`, separate classical and CNN preprocessing contracts,
  the 1,838-value classical feature contract, model-specific scaling and
  grouped-fold searches, native score semantics, tracked shared specifications,
  and commit-based access to the pre-consultation baseline at `72f4d56`.
- The completed artifact/dashboard slice allowlists trusted local scikit-learn
  Pipeline joblib artifacts and PyTorch weights-only CNN artifacts, requires
  family-specific compatibility identities (including model-specific classical
  feature-set fingerprint sources), and locks one-model dashboard selection
  without fallback or ensemble behavior.
- Phase 2 validated both official NLM patient mappings, canonicalized 200
  patients (including both `C47P8` acquisition keys), hashed and decoded all
  27,558 images, found no corrupt or exact-duplicate images, and generated the
  fixed leakage-safe assignment: 19,305 train, 4,157 validation, and 4,096
  sealed test images. No patient, SHA-256 group, or merged leakage component
  crosses a partition.
- The generated manifest fingerprint is
  `88df862ab34bc366f685fcb88410698093e5366077a8fe77eb41108b4a64221f`;
  the split fingerprint is
  `ca59c62b189155f766a648818966c8c3691d17c9cbc7b88a21c1a82051947320`.
- Manifest artifact writes fail closed when an existing CSV/sidecar pair is
  incomplete, internally inconsistent, or has a different manifest or split
  fingerprint. The writer recomputes incoming and persisted fingerprints and
  permits only identity-preserving, same-split regeneration. It also rejects
  identical, filesystem-equivalent, or nested CSV and JSON output paths before
  writing.
- Official patient-mapping parsing discards only trailing CSV padding; omitted
  list elements and other interior empty columns are rejected as malformed.
  Exact filename coverage is enforced without hard-coded patient-row counts.
- Dataset discovery fails on unexpected top-level class directories before
  mapping validation, hashing, or partition assignment begins.
- The manifest command reads its expected per-class image count, split
  fractions, and random seed from the validated pipeline configuration rather
  than duplicating those values.
- The completed Phase 3 implementation centralizes model-family square padding
  and bilinear resizing, preserves the 64 by 64 RGB classical output, and uses
  one canonical CNN preprocessing function. The CNN path returns a contiguous
  float32 CHW array at 128 by 128 after selecting the normalization tied to the
  configured EfficientNetB0 or ResNet50 Torchvision weight identifier. The
  batch adapter only stacks calls to that one-image transform and adds no
  augmentation. This phase does not add PyTorch/Torchvision package pins before
  the planned hardware check.
- Synthetic tests cover RGB, grayscale, and RGBA inputs; both approved weight
  identifiers; aspect-preserving black padding; bilinear resizing; output
  layout and dtype; rejection of unknown backbones and weight identifiers; and
  exact batch-versus-single-image parity across the complete non-augmentation
  transform. A delegation test prevents the batch path from bypassing the
  canonical one-image transform.
- Phase 4 now has independent deterministic extractors for the locked
  1,764-value grayscale HOG block, foreground-only 26-bin uniform-LBP
  histogram, and foreground-only 48-value per-channel HSV histograms. The
  histogram extractors reuse the canonical exact-black foreground mask,
  preserve empty masks as finite zero vectors, and L1-normalize non-empty LBP
  and individual HSV channel histograms. Focused synthetic tests cover locked
  HOG parameter routing, shape, finiteness, repeatability, foreground-mask
  delegation, empty masks, and histogram normalization.
- The classical composition boundary delegates to those three extractors in
  fixed HOG, LBP, then HSV order; preserves exact slices `0:1764`,
  `1764:1790`, and `1790:1838`; and returns one contiguous, finite 1,838-value
  vector. Synthetic tests lock delegation, order, boundaries, foreground-only
  normalization, empty-mask behavior, configured length, and defense-in-depth
  finite-value validation.
- Phase 4 now fingerprints every preprocessing and extraction setting that
  affects the classical vector, reuses the order-independent immutable
  manifest fingerprint as the source identity, and combines both into a
  deterministic cache key. Cache writes store the finite feature matrix,
  binary labels, and one unique repository-relative manifest ID per row in an
  NPZ file with a versioned JSON metadata sidecar. The writer derives IDs and
  labels directly from the manifest rather than accepting independent arrays.
  The sidecar binds the ordered NPZ arrays with a content fingerprint, and the
  loader requires IDs and labels to equal the expected manifest row-for-row.
  Loading fails closed on missing pairs, incompatible schemas or dimensions,
  stale feature/source fingerprints, altered composite or content identities,
  noncanonical paths, reordered or foreign IDs, incorrect labels, malformed
  arrays, non-finite values, or row-identity misalignment. Synthetic tests
  cover deterministic identity, round trips, stale-cache rejection, metadata
  and NPZ tampering, exact row order, canonical paths, and row contracts without
  accessing the dataset.
- Phase 4 now has a manifest-authenticated batch extraction command. It verifies
  the complete manifest identity before dataset access, preserves exact manifest
  row order, verifies each image checksum and dimensions, delegates to the
  canonical classical preprocessing and feature-composition functions, reports
  progress, and writes through the atomic cache writer only after all rows
  succeed. Both cache destinations are rejected before image access when they
  resolve or are filesystem-equivalent to the configuration, manifest, or any
  manifest-listed image. Synthetic tests cover row alignment, progress events,
  manifest authentication, changed source bytes, unsafe paths, protected-input
  aliases, and cache integration.
- Phase 5 now has a closed three-family classical pipeline factory. Every call
  returns fresh unfitted estimator instances: fold-scaled Gaussian Naive Bayes,
  unscaled Random Forest with configured seed and worker count, or a
  fold-scaled configured LinearSVC/RBF-SVC branch. The slice applies only fixed
  estimator invariants, keeps PCA absent and SVC probability estimation
  disabled, rejects unknown keys or branches, and performs no fitting or data
  access. Focused tests lock exact keys, structure, configuration routing,
  instance freshness, and rejection behavior.
- Phase 5 now persists one authenticated shuffled five-fold
  `StratifiedGroupKFold` assignment over training rows only and reuses it for
  every classical candidate. The fold artifact rejects incomplete pairs,
  provenance mismatches, tampering, missing training rows, foreign rows, and
  patient, checksum, or merged leakage-group crossings.
- The locked grouped search completed all 7 Gaussian Naive Bayes, 30 seeded
  Random Forest, and 21 SVM candidates: 58 candidates and 290 fold fits with no
  failed folds. Its reviewed immutable evidence is tracked under
  `reports/experiments/`, while the mutable checkpoint remains ignored under
  `data/processed/`. Validation and the sealed test partition remain unopened.
- The reviewed Phase 5 search snapshot now passes a fail-closed evidence loader
  that authenticates its companion SHA-256, locked 58-candidate plan, all 290
  completed folds, finite metric records, row counts, and exactly recomputed
  candidate summaries before selection. The initial SVM rule left `svm-rbf-12`
  (`C=10`, `gamma=0.01`) and `svm-rbf-16` (`C=100`, `gamma=0.01`) exactly tied
  on mean recall, mean F1, and recall variability. A transparent protocol
  clarification added ascending canonical parameters as the final same-branch
  tie-breaker without consulting validation or test evidence. The selected SVM
  is `svm-rbf-12`, recorded under `reports/experiments/`.
- All seven GNB candidates tied on grouped-CV recall, F1, and variability. The
  locked training-only benchmark used the same stratified 128-row sample for
  every candidate and passed zero validation/test rows to fitting or timing.
  It selected `gaussian_naive_bayes-06` (`var_smoothing=1e-7`) by measured mean
  latency; that small workstation-specific lead is below observed timing
  variation, and the candidate also had the smallest serialized artifact.
  Random Forest selected `random_forest-22`. The cross-family recall-first rule
  advances `svm-rbf-12`; the complete authenticated decision is tracked under
  `reports/experiments/phase5_classical_selection.json`.
- Future checkpoint resumes fail closed when the current source-code identity
  differs from the source identity that created the checkpoint, in addition to
  the existing environment, data, fold, feature, and candidate-plan guards.
- Resume checkpoint writes preserve every previously recorded candidate,
  including records later than the candidate currently being visited, so an
  interruption cannot truncate reusable fold evidence. Search-result paths are
  rejected before writing when they resolve or filesystem-alias the
  configuration, manifest pair, fold pair, feature-cache pair, requirements,
  or fingerprinted source files.
- The authenticated full-dataset extraction completed on 2026-10-25 in 5
  minutes 11 seconds. Its ignored local cache contains 27,558 rows by 1,838
  finite `float64` features and is 260.76 MiB compressed. Loading the cache
  independently verified every manifest ID and label in exact row order, the
  source fingerprint
  `88df862ab34bc366f685fcb88410698093e5366077a8fe77eb41108b4a64221f`,
  feature fingerprint
  `4f5b57fbea74ae1ef6ccacb7a57ced28f956dbb5d0bcac7f331410e9974a89a5`,
  content fingerprint
  `4584688cb66b9fadc9a3969c24a3cfe9dae1715fdb8f6e416d71ae4c357a47b1`,
  and cache key
  `2a0242a78d41eeb6ef775bcd21ce3e2d65ff8324984d43290d645fa08e01793b`.
  No fitting occurred, and no temporary cache files remained.
- The training-only CNN geometry audit authenticated the complete frozen
  manifest and split before image access, then verified the SHA-256, dimensions,
  and class identity of all 19,305 opened training images. It opened zero
  validation or sealed-test images. Mean geometric padding fraction was 0.0974
  overall, 0.1001 for Parasitized versus 0.0948 for Uninfected, and 0.0984 for
  infected-patient images versus 0.0908 for healthy-control images. These are
  descriptive differences and do not establish independence or causation.
- The audit now rejects output paths that resolve or are filesystem-equivalent
  to its configuration, manifest, source files, or any manifest-listed image
  before loading configuration or opening the output. Its saved rerun command
  is built from the actual resolved CLI paths rather than fixed defaults.
- Phase 5 validation is complete for the three frozen classical winners. The
  evaluator authenticates the manifest and split, full feature cache, complete
  search evidence, selection source chain, and exact frozen candidate identities
  before fitting. It fits 19,305 training rows, evaluates 4,157 validation rows,
  and passes zero sealed-test rows to fitting, prediction, or native scoring.
  Frozen report writes refuse incomplete or existing output pairs.
- Validation metrics were: GNB recall `0.7507`, precision `0.7544`, F1 `0.7526`,
  specificity `0.7631`, balanced accuracy `0.7569`, ROC-AUC `0.8297`; Random
  Forest recall `0.9575`, precision `0.9665`, F1 `0.9619`, specificity `0.9678`,
  balanced accuracy `0.9626`, ROC-AUC `0.9913`; SVM recall `1.0000`, precision
  `0.5241`, F1 `0.6877`, specificity `0.1198`, balanced accuracy `0.5599`,
  ROC-AUC `0.7961`.
- The predeclared report-only investigation classified the SVM as
  `severely_positive_biased`: it predicted Parasitized for `93.91%` of
  validation rows, with 1,858 false positives and zero false negatives. It was
  not constant-positive. Validation does not change `svm-rbf-12` parameters,
  its native zero decision boundary, or its advancement to optional ablation.
- The immutable validation report is
  `reports/experiments/phase5_classical_validation.json`, with SHA-256
  `088919699d25eb791185820191a7e55be000733e2856460268bc4292b62b1941`.
  It records one earlier interrupted, unreported process attempt whose in-memory
  model completion is unknown. No prior metric was observed or used, no artifact
  was written, and no selection changed, but the completed reporting run may
  have recomputed models completed before interruption.
- Phase 6 hardware feasibility is complete at batch size 8 on the AMD Radeon RX
  6600 using Python 3.11.15, PyTorch 2.4.1, Torchvision 0.19.1, and
  torch-directml 0.2.5.dev240914. Both EfficientNetB0 and ResNet50 completed
  the locked frozen-head and final-stage-unfrozen optimizer steps using only an
  authenticated balanced training batch; zero validation or test images were
  opened. ResNet50 is operationally feasible, but this result does not select
  a predictive winner.
- The reviewed feasibility evidence is
  `reports/experiments/phase6_cnn_hardware_feasibility_review.json`. It binds
  the preserved raw report by SHA-256, records conservative DirectML allocation
  estimates of 22.75 MiB for EfficientNetB0 Stage 2 and 275.17 MiB for
  ResNet50 Stage 2, and documents that `aten::log_sigmoid_forward` fell back to
  CPU. The three-batch timings are feasibility evidence rather than a stable
  speed comparison.
- EfficientNetB0 is now preselected as the sole active CNN backbone based on
  scope control and efficiency, not predictive superiority. ResNet50 remains
  in the historical feasibility evidence only. The three EfficientNetB0 seeds
  will characterize training stability rather than perform backbone selection.
- The CNN augmentation slice is complete. A separate seeded training API
  applies independent horizontal and vertical flips followed by a randomly
  selected 0, 90, 180, or 270 degree transpose after canonical square padding
  and resizing and before weight normalization. The existing deterministic
  single-image and batch APIs remain augmentation-free for validation, test,
  and dashboard inference.
- The reusable two-stage EfficientNetB0 trainer is complete. Stage 1 trains
  only the one-logit head; Stage 2 begins from Stage 1's lowest-validation-BCE
  checkpoint and unfreezes only the final feature stage plus the head. Both
  stages keep BatchNorm frozen, use AdamW, stop after four consecutive epochs
  without improvement, and restore the lowest-loss checkpoint rather than the
  final attempted epoch. The locked limits are 15 and 20 epochs.
- The completed three-seed stability runner authenticates the fixed manifest,
  uses seeded augmentation only for 19,305 training rows, uses deterministic
  preprocessing for 4,157 validation rows, and never constructs a test loader.
  It records per-epoch histories and validation metrics, saves one CPU
  weights-only checkpoint after each completed seed, and atomically updates a
  resumable report. `--status` reads current seed/stage/epoch evidence, while
  `--pause` finishes the active epoch and saves model, optimizer, early-stopping,
  shuffle, augmentation, and Torch random states. Resume checksum-verifies the
  completed leading seed sequence, rejects source/environment/config/data drift,
  skips completed seeds, and continues the active seed at its next epoch. A
  separate `--preflight-only` path checks one batch per development partition
  and one DirectML forward pass.
- Active-epoch checkpoints use generation-specific seed/stage/epoch filenames.
  Each new generation is written first, the report is atomically published with
  its path and checksum second, and only then is the previously authenticated
  generation removed. Seed completion follows the same publish-before-delete
  ordering, so interruption or report-write failure preserves the last
  resumable checkpoint.
- Phase 6 CNN stability characterization is complete for seeds 42, 43, and 44.
  Mean validation recall was `0.9487` with standard deviation `0.0046`, mean F1
  was `0.9569` with standard deviation `0.0003`, and mean ROC-AUC was `0.9920`
  with standard deviation `0.0001`. No favorable seed was selected, no
  predictive backbone comparison was performed, and the held-out test
  partition remained sealed.
- The reviewed stability evidence is
  `reports/experiments/phase6_cnn_stability_review.json`. It authenticates the
  complete raw report and three local weights-only checkpoints. All checkpoint
  hashes match and each checkpoint loads as a 360-entry state dictionary with
  PyTorch's weights-only loader. The checkpoint binaries remain local and are
  excluded from Git.
- The final EfficientNetB0 refit protocol is frozen at seed `42`, seven Stage-1
  epochs, twenty Stage-2 epochs, and decision boundary `0.5`. These are the
  median best epoch counts across the three stability runs. The twenty-epoch
  Stage-2 cap is retained rather than extended after reviewing validation
  evidence.
- Phase 7 trusted artifact loading now authenticates fixed local paths, adjacent
  metadata identity, exact class and native-score semantics, raw artifact
  SHA-256, recomputed manifest and split assignments, and family-specific
  feature or transform compatibility before deserialization. The three
  classical loaders then require their exact fitted pipeline structures; SVM
  is restricted to `svm-rbf-12`. The CNN loader uses weights-only CPU loading,
  strict state-dictionary matching, finite tensors, and offline reconstruction
  with `pretrained=False`.
- Artifact metadata schema v2 now requires lifecycle provenance. The active
  Phase 7 contract accepts only artifacts explicitly labeled
  `development_demo`, fitted on `training_partition`, backed by
  `validation_only` evaluation evidence, and containing no final-test evidence.
  This prevents a stability checkpoint from being relabeled as the future
  train-plus-validation final refit merely by copying or renaming it. The
  dashboard exposes the authenticated artifact role and training scope.
- Phase 7 now has a CNN development-artifact publication boundary. It accepts
  only bytes matching the seed-42 checksum in the tracked stability review,
  requires that review to show the test partition remained sealed, validates
  the weights-only state dictionary strictly against the offline EfficientNetB0
  architecture, recomputes split and transform identities, refuses to
  overwrite either fixed output, prepares both temporary files, then commits
  `weights.pt` before `metadata.json`. Published metadata records seed 42, the
  stability-checkpoint source role, source checksum, and review identity; the
  loader rejects false seed, source-role, or source-checksum claims.
- Phase 7 development publication completed on 2026-11-18. GNB candidate
  `gaussian_naive_bayes-06` fitted 19,305 training rows in 0.82 seconds and
  produced SHA-256
  `d61c64dd8d705afbcea8a08f9e33d4a0b68e49fc8121ad82c712ae2d7fac40a5`;
  RF candidate `random_forest-22` fitted the same rows in 989.35 seconds and
  produced
  `28fc9b642326a2fa22d4dffb826b50a05113c6b06b9a0aaf1fb40ee1addacf2b`;
  SVM candidate `svm-rbf-12` fitted them in 787.69 seconds and produced
  `c4ce644792f4005b4b96f6badc879055dd1f6d2b9446e1c8d842fc278e91924a`.
  Each records zero validation/test rows fitted. The CNN artifact exactly
  preserves the reviewed seed-42 checksum
  `7a5b83a900e1f4e8502a5d8778b7523afd53d02ce22d2fcf734a2a79015e4044`.
  All four pairs freshly reloaded and no temporary staging file remained.
- A development-evidence dashboard verification used validation image
  `C100P61ThinF_IMG_20150918_144104_cell_162.png`. All four selectors rendered
  Parasitized without UI errors or exceptions: GNB score `1.0000`, RF score
  `0.9957`, SVM decision margin `0.0055`, and CNN sigmoid score `0.9940`.
  These are model-native uncalibrated scores and are not cross-model confidence
  comparisons. No held-out test image or final-test metric was used.
- Measured offline CNN reconstruction on 2026-11-18 authenticated the reviewed
  seed-42 checkpoint SHA-256
  `7a5b83a900e1f4e8502a5d8778b7523afd53d02ce22d2fcf734a2a79015e4044`,
  strictly loaded all 360 entries with no missing or unexpected keys, and
  produced one finite `(1, 1)` CPU output from a synthetic float32
  `(1, 3, 128, 128)` tensor in evaluation mode without requesting pretrained
  weights. This verifies reconstruction plumbing, not preprocessing parity,
  calibration, predictive validity, or the future final-refit artifact.
- Phase 7 classical single-image inference now delegates to the canonical
  deterministic preprocessing and 1,838-feature composition path, invokes the
  selected pipeline's native prediction API, and returns one shared result
  contract. GNB and Random Forest expose the Parasitized-class probability with
  no invented universal boundary; SVM exposes its signed decision margin and
  preserves the inclusive native `0.0` boundary. All scores are explicitly
  uncalibrated.
- Phase 7 CNN single-image inference now delegates to the canonical
  deterministic EfficientNetB0 transform, requires one finite float32 CHW
  image and exactly one finite `(1, 1)` logit, runs in evaluation/inference
  mode, and applies sigmoid exactly once. It preserves the frozen inclusive
  `0.5` boundary, so a zero logit produces score `0.5` and class Parasitized;
  the score remains explicitly uncalibrated.
- The first Phase 7 dashboard slice now renders the configured four-model
  single selector and educational disclaimer, rejects oversized or unapproved
  uploads before decoding, validates decoded image dimensions before preview,
  loads only the selected trusted artifact, and uses content-derived config,
  artifact-pair, and manifest-pair identities to invalidate its model cache. It
  displays the predicted
  class and native uncalibrated score, marks final-test fields as unavailable
  while the test partition is sealed, and reports selected-model failures
  without fallback. A headless Streamlit smoke run renders the shell with zero
  application exceptions. Additional harness checks preserve native-score
  display for a Parasitized result, verify classical-versus-CNN adapter
  dispatch, and require selected-model errors to state that no fallback ran.
  Model details display the model-family compatibility fingerprint that artifact
  loading has already required to match metadata, separately from the complete
  configuration-file hash. Tests prove dashboard-only wording does not change
  the CNN transform identity while a relevant preprocessing change does.
  Cache tests prove identity stability for unchanged inputs and invalidation
  when configuration, artifact, artifact metadata, manifest, or manifest
  metadata bytes change without a filename change. A deleted manifest
  dependency also fails before a cached model can be returned.
- Phase 7 artifact metadata schema v3 binds every model to both the immutable
  manifest fingerprint and the path-to-partition split fingerprint. Fresh loads
  therefore reject a model when labels, patient identities, or image checksums
  change even if every path remains in the same partition. CNN publication also
  compares the reviewed manifest, split, and transform fingerprints with the
  authenticated current inputs before copying the reviewed seed-42 weights.
- CNN model details now display the selected seed-42 checkpoint's own validation
  recall and F1 rather than the three-seed stability averages. The dashboard
  authenticates the complete stability report against the checksum sealed in
  the tracked review and confirms that the run checksum identifies the reviewed
  seed-42 checkpoint before using its metrics.

## Immediate next slice

Phase 7 is complete: all four training-only development artifact pairs publish,
authenticate, reload, infer, and render through the dashboard while the held-out
test remains sealed. Begin the roadmap's Phase 7.5 whole-codebase complexity
audit next. Do not mislabel these development artifacts as future
train-plus-validation final refits, and do not claim that EfficientNetB0 was
selected as the best CNN backbone.

After the Phase 7 gate is met, complete the roadmap's Phase 7.5 audit of the
entire codebase before holding the Phase 8 scope gate. Do not infer that code is
removable solely because direct callers are absent: account for CLI entry
points, indirect and dynamic use, framework discovery, generated artifacts,
and documented workflows. Simplification must preserve supported behavior,
measured evidence, required safety and reproducibility contracts, and the
sealed test partition.

## Workstation setup

- Pull the active branch to obtain the shared overview, roadmap, handoff, agent
  instructions, and quality checklist.
- Do not copy `.venv`. Create or activate a Python 3.11 environment, install
  the pinned requirements, run the built-in environment report to a
  workstation-specific ignored output, run `pip check`, and rerun the full test
  suite before implementation.
- Raw data is read-only and excluded from Git. Confirm its expected local path
  before any data-dependent work.
- `learning/plan.md` and `learning/knowledge-graph.md` remain optional private
  learning records and must be transferred separately if desired.

