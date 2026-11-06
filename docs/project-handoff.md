# Project Handoff

Last updated: 2026-11-06

Read this file for the current project state and immediate next action. Stable
scope belongs in `docs/project-overview.md`; detailed decisions belong in the
tracked specifications; phase history and gates belong in the roadmap.

## Current position

- Active branch: `codex/phase5-shared-folds`, created from refreshed
  `origin/main` at `83a70e9` after the Phase 5 classical-registry merge.
- Latest committed implementation baseline: `83a70e9`, which ignores generated
  Graphify output over the merged Phase 5 classical-registry implementation.
- Latest measured full suite: 1,752 passed in 16.34 seconds on 2026-11-06 on
  the Phase 5 classical-selection working tree. Repository-wide Ruff passed for
  the milestone scope; the separate untracked exploratory notebook is excluded.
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

## Immediate next slice

Produce validation reports for the three frozen classical baselines without
changing the selected configurations or the advancing SVM. Keep the held-out
test partition sealed.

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

