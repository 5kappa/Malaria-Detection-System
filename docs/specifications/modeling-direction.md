# Modeling Direction Decision Record

Status: Experimental plan finalized; conditional implementation details deferred  
Decision date: 2026-10-08  
Last updated: 2026-10-17

## Purpose and authority

This tracked document records the adviser-driven change in the capstone's
modeling direction. It is the source of truth for the model lineup, comparison
design, and staged feature experiments while executable contracts are migrated
and after that migration is complete.

Where a migration conflict remains, it supersedes the older executable
assumption in `configs/pipeline.json`, validation code, or related tests. The
active requirements, architecture, overview, and checklist have been aligned
with this record. Non-conflicting decisions about the dataset, split isolation,
reproducibility, educational-only wording, and local operation remain in force.

## Problem statement

Classify one segmented red-blood-cell image as either `Parasitized` or
`Uninfected`. The system remains an educational research prototype and must not
be presented as a medical device or clinical diagnosis.

## Primary comparison

The main study compares three classical machine-learning families using
handcrafted image features against one convolutional neural network using
learned image representations:

1. Gaussian Naive Bayes (GNB)
2. Random Forest (RF)
3. Support Vector Machine (SVM)
4. Convolutional Neural Network (CNN)

Logistic Regression, Decision Tree, and k-Nearest Neighbors are no longer part
of the approved main-model lineup.

### SVM selection rule

Linear SVM and RBF-SVM are candidate configurations within the single SVM model
family. They will be compared by an exhaustive grid search using only the 70%
training partition. Cross-validation uses five-fold `StratifiedGroupKFold`
with shuffling, random seed `42`, and the merged `leakage_group_id` as the
grouping variable. The same folds must be reused for both branches, and every
candidate must be evaluated through a pipeline whose `StandardScaler` is fitted
inside the current fold.

The locked search space is:

1. **Linear branch:** `LinearSVC` with `C` in `[0.001, 0.01, 0.1, 1, 10]`,
   `loss="squared_hinge"`, `penalty="l2"`, `dual="auto"`, and
   `max_iter=10000`.
2. **RBF branch:** `SVC(kernel="rbf", probability=False)` with `C` in
   `[0.1, 1, 10, 100]` and `gamma` in `["scale", 0.0001, 0.001, 0.01]`.

Both branches begin with `class_weight=None`. This is 21 candidate
configurations and 105 cross-validation fits. For each candidate, record mean
and fold-level Parasitized recall, F1, precision, balanced accuracy, ROC-AUC,
recall variability, and training time.

Selection is deterministic:

1. find the highest mean grouped-CV Parasitized recall;
2. among candidates no more than `0.005` absolute recall below that result,
   choose the highest mean F1;
3. if still tied, choose the lowest fold-to-fold recall variability;
4. if a Linear and an RBF candidate remain tied, choose Linear for its lower
   inference cost and simpler deployment; and
5. if candidates from the same branch remain tied, choose the ascending
   canonical serialized parameter mapping.

The fifth step was added transparently on 2026-11-06 after the authenticated
grouped-CV result exposed an exact same-branch tie between `svm-rbf-12` and
`svm-rbf-16`. It completes the deterministic policy without consulting
validation or held-out test evidence and selects `svm-rbf-12`; it is not a
claim that `C=10` is empirically superior to `C=100` outside the recorded tie.

Do not enable probability estimation during this search. Any probability
calibration or classification-threshold study is a separate, later decision
and must use non-test data. After selecting the SVM configuration by grouped
training cross-validation, preserve its training-CV result for the baseline
classical advancement rule below. Validation may report the frozen baseline
SVM, but must not change which classical classifier advances to ablation. Do
not refit for or open the held-out test set until the baseline-versus-ablation
scope gate is resolved and every final pipeline is frozen. The held-out test
set must not influence kernel, hyperparameter, feature, calibration, threshold,
or advancement decisions.

### Baseline classical advancement rule

GNB, Random Forest, and the selected SVM configuration first receive the same
locked 1,838-value HOG/LBP/HSV baseline. Each family uses its predeclared,
model-appropriate training pipeline and bounded hyperparameter procedure, but
all three use the same leakage-component-grouped training folds, positive
class, metrics, and split. Model-specific scaling remains part of the pipeline:
GNB and SVM standardize inside each fold, while Random Forest remains unscaled.
PCA is not part of any baseline candidate.

The non-SVM baseline searches preserve the bounded, non-conflicting portions
of the existing configuration:

1. **GNB:** exhaustively evaluate `var_smoothing` in `[1e-12, 1e-11, 1e-10,
   1e-9, 1e-8, 1e-7, 1e-6]` through the fold-local `StandardScaler` pipeline.
   This is seven candidates and 35 grouped-CV fits.
2. **Random Forest:** use a seeded 30-candidate random search without PCA or
   scaling over `n_estimators` in `[200, 400, 600]`, `max_depth` in `[None, 10,
   20, 30]`, `min_samples_split` in `[2, 5, 10]`, `min_samples_leaf` in
   `[1, 2, 5]`, `max_features` in `["sqrt", "log2", None]`, and
   `class_weight` in `[None, "balanced", "balanced_subsample"]`. Use random
   seed `42`; this is 150 grouped-CV fits.

For GNB and Random Forest candidates, use the same within-family ordering as
the SVM where applicable: highest mean recall; candidates within `0.005`
absolute recall by higher mean F1; then lower recall variability; then lower
measured inference latency, smaller artifact, and stable serialized parameter
order. Record every sampled Random Forest configuration so the search is fully
reproducible. Parallel-worker counts may be set after hardware measurement but
must not change the sampled candidates or folds.

The training-only tie benchmark was locked before execution on 2026-11-06. It
refits tied candidates on all 19,305 training rows, uses one seed-42 stratified
sample of 128 training rows for every candidate, performs three warm-up rounds
and twenty measured single-image rounds, and deterministically shuffles
candidate and sample order per round. Each timing call produces both the class
prediction and native score. Artifact size uses joblib compression level 3.
The benchmark passes no validation or test rows to fitting or timing. All seven
GNB candidates tied on grouped-CV metrics; the benchmark selected
`gaussian_naive_bayes-06` (`var_smoothing=1e-7`) by the lowest measured mean
latency, and it also produced the smallest serialized artifact. The latency
lead is smaller than its observed timing variation and is recorded as a
workstation-specific deterministic tie-break, not a general speed claim.

Select exactly one classical classifier to advance to optional feature
ablation using training-partition grouped-CV results only:

1. highest mean Parasitized recall;
2. among classifiers no more than `0.005` absolute recall below that result,
   highest mean F1;
3. if still tied, lowest fold-to-fold recall variability;
4. if still tied, lowest measured mean inference latency under the same
   benchmark protocol;
5. if still tied, smallest serialized artifact; and
6. if every recorded quantity is tied, ascending stable model key.

This selected baseline classifier is the strongest of the evaluated baseline
configurations under the predeclared rule; it is not claimed to be universally
the best classical algorithm. Do not replace it later because another model
looks preferable on validation or test data. The baseline comparison for all
three classifiers remains a required reported result.

### Working research question

How does a CNN using learned image representations compare with GNB, Random
Forest, and a grouped-CV-selected SVM configuration using handcrafted image
features when classifying segmented red blood cells as parasitized or
uninfected?

### Research framing and optional uncertainty analysis

A formal hypothesis test is not required for this capstone. The working
research question above is therefore the primary framing. The required model
comparison reports Parasitized recall as the primary metric and F1 as the
secondary metric, with precision, balanced accuracy, ROC-AUC, false-negative
counts, and confusion matrices as supporting descriptive evidence.

For learning purposes, the following hypotheses may be retained as an optional
statistical framing, but the final report must not claim statistical
significance unless an appropriate formal test is later specified and run:

- **Learning-only null hypothesis:** The evaluated CNN and classical pipelines
  have no difference in performance on this dataset.
- **Learning-only alternative hypothesis:** At least one evaluated pipeline
  differs in performance on this dataset.

If time remains after the optional feature ablation, use a patient-cluster
bootstrap to report 95% confidence intervals for recall and F1 and, where
useful, paired differences between frozen models. Canonical patients, not
individual cell images, are the resampling units, and all cells from a sampled
patient remain together. This bootstrap is uncertainty estimation rather than
a required null-hypothesis significance test. Its exact resample count and
interval construction method must be fixed before it is run and must not be
chosen using favorable results.

All conclusions apply only to the evaluated configurations and dataset. They
do not generalize to all classical machine learning or all deep learning.

## Preserved experimental decisions

- Dataset: NIH segmented malaria-cell images, expected to contain 27,558 images
  split evenly between `Parasitized` and `Uninfected`.
- Dataset identity audit: the official `patientid_cellmapping_parasitized.csv`
  and `patientid_cellmapping_uninfected.csv` files exactly match all 13,779
  local images in each class, with no missing or extra filenames. After
  canonicalizing each mapping key to the prefix before case-insensitive `thin`,
  the local collection contains 150 infected patients and 50 healthy controls,
  for 200 patients total. The 150 infected patients occur in both mappings
  because they contribute parasitized and uninfected cells; the 50 patients
  found only in the uninfected mapping are the healthy controls.
- Mapping-key exception: patient `C47P8` appears under two acquisition keys,
  `C47P8thinOriginalOlympusCX21` and `C47P8thin_Original_Motic`. These must be
  assigned the same canonical patient ID and kept in the same partition. The
  uncanonicalized files therefore contain 151 and 201 mapping rows even though
  they represent 150 infected and 200 total patients.
- Positive class: `Parasitized`, encoded as `1`.
- Split: fixed leakage-component-grouped 70% training, 15% validation, and 15%
  test. The manifest must derive `leakage_group_id` as the connected component
  formed by same-canonical-patient or same-SHA-256 relationships. Every cell
  and microscope field in one component must remain in exactly one partition,
  and training cross-validation must use this same component identifier.
- Patient/case identity source: prefer the official patient-to-cell mapping
  when it can be matched to the local dataset version. If it cannot, use a
  validated filename-derived case identifier. The currently observed filename
  convention uses the prefix before `Thin`/`thin` as the candidate case ID and
  the stem before `_cell_<number>` as the candidate microscope-field ID.
- Exact-duplicate protection remains mandatory. SHA-256-identical images must
  stay together even if metadata or filename-derived identifiers disagree;
  such conflicts merge their patient components transitively and are reported
  before splitting.
- Split assignment should preserve infected-patient versus healthy-control
  representation and approximate the cell-label proportions in every
  partition. Exact cell balance is secondary to source isolation.
- Base random seed: `42` where supported. The only planned repeated-seed
  exception is EfficientNetB0 stability characterization using `42`, `43`, and
  `44`; the final CNN artifact returns to seed `42`.
- Baseline classical image preprocessing: RGB conversion, aspect-preserving
  centered black square padding, and bilinear resizing to 64 by 64.
- Primary selection metric: Parasitized recall.
- Secondary selection metric: F1.
- Final-test isolation: feature, model, threshold, kernel, and hyperparameter
  decisions must not use held-out test evidence.

The classification and prediction unit remains one cell image. Patient/case
identity controls partition and fold membership only; it is not an input
feature. This design evaluates whether the models generalize to cells from
unseen patients rather than benefiting from patient-, slide-, stain-, or
microscope-specific source leakage.

The classical padding decision intentionally supersedes the earlier direct-warp
baseline before feature extraction or model training. A training-partition-only
manifest audit found that 61.0% of 19,305 images had squareness of at least 0.90,
while 39.0% fell below 0.90 and 11.4% fell below 0.80. The below-0.90 rate
differed by 3.1 percentage points between labels and 4.4 percentage points
between infected-patient and healthy-control cohorts. This evidence favored
geometric preservation without using validation or sealed-test observations.

## Stage 1: complete baseline project

Stage 1 must produce a complete end-to-end project before optional feature
expansion consumes the schedule.

### Classical baseline representation

The locked baseline feature vector is:

1. **HOG:** grayscale input, 9 orientations, 8 by 8 pixels per cell, 2 by 2
   cells per block, L2-Hys block normalization, square-root transform, and a
   flattened feature vector. For a 64 by 64 image this produces 1,764 values.
2. **Global LBP:** grayscale input, uniform method, radius 3, 24 sampling
   points, and one 26-bin L1-normalized histogram. Histogram counts exclude
   black background pixels. This produces 26 values.
3. **Global HSV:** separate 16-bin histograms for hue, saturation, and value,
   each L1-normalized and concatenated. Histogram counts exclude black
   background pixels. This produces 48 values.

The feature blocks are concatenated in the fixed order HOG, LBP, then HSV for a
total of **1,838 values per cell image**. No spatial subdivision, GLCM, or
candidate parasite-region morphology is part of the baseline.

All three classical models receive the same baseline representation. The SVM
and GNB pipelines standardize features using a scaler fitted only inside the
current training fold or training partition. Random Forest receives the
unstandardized concatenated vector because tree splits do not require feature
scaling. Any other learned transformation must likewise be fitted without
access to validation or test patients.

The foreground mask is computed from the canonical 64 by 64 RGB classical
image after padding and resizing. A pixel is foreground when any RGB channel
differs from the configured black padding color `[0, 0, 0]`; therefore only an
exact-black pixel is background. The centralized rule returns a boolean mask
with the same spatial shape as the classical image. An all-black canonical
image deterministically produces an all-false mask. This is a nonblack-content
mask for excluding padding and other exact-black pixels, not a biological cell
segmentation. Global and spatial histograms, candidate-region morphology, and
masked GLCM must reuse this function rather than reimplementing the rule.

A training-only aggregate audit used all 19,305 training images from manifest
fingerprint `88df862ab34bc366f685fcb88410698093e5366077a8fe77eb41108b4a64221f`
and split fingerprint
`ca59c62b189155f766a648818966c8c3691d17c9cbc7b88a21c1a82051947320`.
No image produced an empty mask. Overall foreground coverage ranged from
0.2476 to 0.8723, with mean 0.6934 and median 0.7109. Mean coverage was 0.6876
for 9,696 Parasitized images and 0.6993 for 9,609 Uninfected images. Coverage
averaged 0.2092 below the source bounding-rectangle area fraction because
source crops themselves contain exact-black pixels; the geometric fraction is
therefore only a padding-support upper comparison, not expected cell area.
The audit used the LF-normalized `configs/pipeline.json` SHA-256
`bdcdd0e2891306e36ac3cec2d359e479751e9e27c9230ee29a0a5be1dd233baa`,
Python 3.11.15, NumPy 2.4.6, and Pillow 12.3.0. Before opening any image, it
recomputed both the complete manifest identity fingerprint and the
path-to-partition split fingerprint, then compared both recomputed values with
their independently supplied frozen fingerprints above. It also validated each
class name against the manifest-fingerprinted numeric label. It then read only
authenticated manifest rows whose partition was `train`, verified each image's
SHA-256 against its row, and validated the recorded dimensions against the
decoded source before using them in geometric aggregates. It computed
aggregates without displaying images and did not access validation or held-out
test image files. The executable audit driver is
`src/malaria_detection/foreground_mask_audit.py`, and the tracked evidence is
`reports/foreground_mask_audit.json`. The evidence distinguishes mask
implementation revision `4f82172` from the later audit-driver revision and
records the exact rerun command for both. Provenance hashes for tracked text
files normalize line endings to LF before SHA-256 hashing so they are stable
across Git checkout settings; the ignored generated manifest retains a clearly
named raw-byte SHA-256 alongside its logical manifest and split fingerprints.
Synthetic tests inject an image reader that raises if any validation or test
path reaches file access, and the saved evidence records zero image reads for
both partitions.

### CNN representation

The CNN receives spatial image tensors rather than the handcrafted feature
vector. The locked approach is transfer learning: start from an established
image-classification CNN backbone with publicly available ImageNet-pretrained
weights, replace its original classification head with a project-specific
binary head, train that head on the patient-grouped training data, and then
optionally fine-tune a controlled upper portion of the backbone at a low
learning rate. The final malaria model must be trained by the project; a
third-party model already trained on this malaria-cell collection must not be
used because its prior exposure to validation or test patients cannot be ruled
out.

The hardware-feasibility candidates were **EfficientNetB0** and **ResNet50**,
both with official ImageNet-pretrained weights. Both completed the same small
training-only check, which recorded device detection, errors, conservative
memory evidence, and time per batch without opening validation or test images.
After that check, **EfficientNetB0 was preselected** for the CNN family based on
scope control and efficiency rather than predictive superiority. ResNet50 is
not an active training candidate. Consequently, the project evaluates one CNN
architecture and must not claim to have identified the best-performing CNN
backbone.

### Locked CNN implementation protocol

- **Framework:** PyTorch and Torchvision. Training code must select a verified
  DirectML device when available and otherwise remain runnable on CPU. DirectML
  is not a required deployment dependency. Its exact compatible package
  versions and batch size will be fixed only after the approved hardware
  feasibility check on the Radeon RX 6600.
- **Deterministic input preparation:** apply EXIF orientation, validate the
  decoded image, convert to RGB, preserve aspect ratio by centering the cell on
  a square black canvas, and resize that square to 128 by 128 using bilinear
  interpolation. This is the CNN branch's spatial standardization; it shares
  the classical branch's geometry-preserving padding policy but retains its own
  output size and normalization contract. Before training, report source
  dimensions, aspect ratios, and resulting padding fractions by label and
  patient cohort so padding cannot silently become a source or class shortcut.
- **Pixel normalization:** use the normalization associated with the exact
  official Torchvision pretrained-weight identifier. Record that identifier
  and transformation metadata with the artifact. Do not apply scikit-learn's
  `StandardScaler` to image pixels.
- **Training-only augmentation:** after partition assignment, randomly apply
  horizontal flips, vertical flips, and rotations in multiples of 90 degrees.
  Do not augment validation, test, or uploaded inference images. Do not use
  hue, saturation, brightness, contrast, arbitrary-angle rotation, translation,
  zoom, or crop augmentation in the baseline CNN protocol. The classical
  baseline remains one handcrafted feature vector per original cell image and
  receives no augmented copies; augmentation is specific to CNN regularization.
- **Classification head:** retain the backbone's global average pooling,
  replace its ImageNet classifier with dropout at rate `0.3` followed by one
  linear logit, and apply sigmoid only when a probability is required.
- **Objective:** use `BCEWithLogitsLoss` with no positive-class weighting
  initially. Optimize with AdamW and weight decay `1e-4`.
- **Stage 1:** freeze the full backbone, including Batch Normalization running
  statistics, and train the new head with learning rate `1e-3` for at most 15
  epochs.
- **Stage 2:** restore the best Stage-1 checkpoint, unfreeze only the final
  feature stage while keeping earlier layers and Batch Normalization statistics
  frozen, re-create the optimizer, and fine-tune with learning rate `1e-5` for
  at most 20 epochs.
- **Stopping and checkpointing:** monitor validation binary cross-entropy,
  stop after four consecutive epochs without improvement, and restore the
  checkpoint with the lowest validation loss. Parasitized recall and F1 remain
  evaluation and model-selection metrics rather than early-stopping signals.
- **Decision threshold:** use `0.5` for the baseline comparison. Threshold
  optimization is not part of the baseline protocol.
- **Reproducibility:** use the fixed patient partitions and random seeds `42`,
  `43`, and `44` to characterize EfficientNetB0 training stability; record
  package versions, weight identifier, transformations, immutable manifest
  fingerprint, split fingerprint, seed, and training history.

The predeclared CNN geometry audit used all 19,305 training images and opened
zero validation or held-out test images. Geometric padding fraction was defined
as `1 - min(width, height) / max(width, height)`, which is the square-canvas
area not occupied by the source bounding rectangle before the shared 128 by 128
resize. Overall mean padding fraction was 0.0974 and median was 0.0764. The
means were 0.1001 for 9,696 Parasitized images and 0.0948 for 9,609 Uninfected
images, an absolute difference of 0.0053. Mean padding was 0.0984 for 16,907
images from 105 infected patients and 0.0908 for 2,398 images from 35 healthy
controls, an absolute difference of 0.0075. The fraction below 0.90 squareness
was 40.5% versus 37.4% by class and 39.5% versus 35.1% by cohort. These are
descriptive differences, not evidence of statistical independence or a causal
biological effect; the padding remains a visible source-geometry signal that
the CNN could learn.

Before image access, the audit authenticated the complete frozen manifest and
split identities, then authenticated each class name from its fingerprinted
numeric label. It opened only training rows and verified every opened image's
SHA-256 and decoded dimensions before aggregation. The executable driver is
`src/malaria_detection/cnn_geometry_audit.py`, and the tracked evidence is
`reports/cnn_geometry_audit.json`. The report records source/config hashes,
the raw generated-manifest hash, Python and package versions, the preprocessing
implementation revision, and the exact rerun command.

The EfficientNetB0 stability study completed for seeds `42`, `43`, and `44`
without selecting a favorable random seed. Mean validation recall was `0.9487`
with standard deviation `0.0046`, mean F1 was `0.9569` with standard deviation
`0.0003`, and mean ROC-AUC was `0.9920` with standard deviation `0.0001`.
These runs characterize optimization stability; they do not constitute an
architecture search. The reviewed record is
`reports/experiments/phase6_cnn_stability_review.json`.

For the final artifact, use seed `42`, refit EfficientNetB0 on training plus
validation for the frozen median best epoch counts of seven Stage-1 epochs and
twenty Stage-2 epochs, and evaluate exactly once on the held-out test partition.
The native decision boundary remains `0.5`. Seeds 42 and 44 reached their lowest
observed Stage-2 validation BCE at the predeclared twenty-epoch cap; retain that
cap rather than extending the schedule after inspecting validation evidence.

Save the final CNN as a PyTorch `state_dict` plus trusted metadata rather than
as a serialized arbitrary Python model. Streamlit inference must reconstruct
the allowlisted backbone and head from metadata, load the trusted local state,
and reuse the same deterministic CNN input preparation and normalization. CPU
inference is the deployment baseline; ONNX export is an optional later
optimization, not part of the baseline.

### Locked output and dashboard integration

- **CNN output:** the training head emits one raw logit. Inference applies
  sigmoid to obtain the CNN's Parasitized model score and uses the locked `0.5`
  threshold for the baseline class decision.
- **Interaction:** the dashboard uses one model selector containing GNB, Random
  Forest, the selected SVM, and the selected CNN. One uploaded segmented cell
  is evaluated by only the currently selected classifier. Switching the
  selection reruns inference with that classifier; there is no automatic
  all-model run, voting, or ensemble conclusion.
- **Primary result:** show the selected classifier's display name, predicted
  class, and native model score. Use the generic term `model score`, never
  `confidence` or `diagnostic probability`.
- **Score meaning:** CNN, GNB, and Random Forest expose a Parasitized score in
  `[0, 1]`; the SVM exposes its signed decision margin with class boundary `0`.
  These native outputs are not calibrated and must not be compared numerically
  across model families.
- **Decision-threshold policy:** use every model's native baseline decision
  rule without validation optimization: CNN sigmoid score at least `0.5`, SVM
  decision margin at least `0`, and the ordinary `predict` behavior of GNB and
  Random Forest (equivalent to choosing the higher class score). Freeze these
  rules before the held-out test evaluation. Precision-recall curves may show
  threshold trade-offs descriptively, but they do not change the baseline
  predictions.
- **Expandable details:** place score type, decision threshold or boundary,
  selected-model validation/final-test recall and F1, inference latency, model
  configuration identity, and the uncalibrated-score explanation in an
  expandable `Model details` section. Dataset-level recall and F1 describe
  performance over labeled evaluation cells; they are not properties of the
  current uploaded image.
- **Safety wording:** keep the segmented-cell input requirement and the
  educational/research-only, non-diagnostic disclaimer visible outside the
  expander.
- **Inference result contract:** return model key, display name, predicted
  label, native score, score type, decision threshold or boundary, latency,
  and compatible metadata from framework-independent inference code. Streamlit
  remains presentation-only.
- **Artifact routing:** use an explicit allowlisted registry keyed by the four
  approved model keys. Classical entries load a trusted local
  `pipeline.joblib`; the CNN entry reconstructs only the selected allowlisted
  backbone with no network download, replaces its head, and loads the complete
  trusted local `weights.pt` state dictionary on CPU using weights-only loading.
  Every model directory contains adjacent versioned `metadata.json`; metadata
  selects only predefined loader behavior and may not specify an arbitrary
  Python import or executable object.
- **Ablation-aware routing:** if optional ablation is completed, only the
  selected baseline classical classifier may use the retained expanded feature
  representation. The other two classical artifacts remain on the common
  1,838-value baseline. Metadata and the details panel must identify the exact
  feature-set fingerprint so this pipeline-level difference is explicit.
- **Caching and failures:** cache the selected artifact by the content identity
  of its configuration, artifact pair, and manifest pair; invalidate the cache
  when any dependency changes or disappears, and show a readable selected-model
  error without attempting a different classifier.
- **Deferred enhancements:** probability calibration, threshold optimization,
  ONNX export, Grad-CAM, uncertainty classes, and ensemble voting are not part
  of the baseline.

### Baseline completion gate

Before beginning optional ablation, the baseline path should be runnable through
dataset validation, fixed splits, feature extraction, model development,
validation comparison, artifact creation, dashboard inference, and report
generation.

The held-out test set should remain unopened until the team reaches a scheduled
scope gate:

- If there is insufficient time for ablation, freeze the baseline protocol and
  perform the single final test evaluation.
- If there is sufficient time, perform Stage 2 using training/cross-validation
  and validation evidence, freeze the resulting feature scope, and only then
  perform the single final test evaluation.
- If the baseline has already been evaluated on the test set, later ablation is
  exploratory and must not trigger repeated test-set model selection.

This gate preserves a complete fallback project without sacrificing test-set
independence.

## Stage 2: optional selected-classical feature-set ablation

Feature-set ablation is a bounded extension, not a prerequisite for completing
the main four-model study. Exactly one reference classifier advances under the
baseline classical advancement rule above so that every feature experiment is
not multiplied across all three classical families. The selected family and
its model-specific preprocessing are then fixed across feature variants. Reuse
the same predeclared tuning procedure, search space, grouped folds, and search
budget for every variant; do not expand the search after seeing ablation
results. If SVM advances, its already selected kernel remains fixed while its
kernel-specific hyperparameters may be reselected within the same branch. If
GNB or Random Forest advances, reuse that family's unchanged baseline search
space and pipeline rules.

Each experiment independently compares one addition against the locked
1,838-value baseline:

1. **Spatial LBP/HSV:** divide the post-resize 64 by 64 image into a fixed 2 by
   2 grid of four 32 by 32 regions. In top-left, top-right, bottom-left, then
   bottom-right order, compute the same foreground-only 26-bin uniform-LBP and
   48-value HSV histograms used globally in the baseline. L1-normalize each
   regional histogram independently and emit an all-zero histogram for a
   region with no foreground pixels. Append spatial LBP before spatial HSV.
   This adds 104 LBP and 192 HSV values, or 296 total, for a 2,134-value
   experiment vector. The global histograms remain present.
2. **Candidate parasite-region morphology:** within the foreground cell mask,
   use a conservative HSV rule requiring blue-purple hue, sufficient
   saturation, and sufficiently low value relative to the foreground cell.
   Form 8-connected components and remove only extremely small isolated noise
   according to a threshold fixed from a patient-diverse training-only mask
   audit. This is a candidate-stain mask, not a claimed ground-truth parasite
   segmentation. Append an 11-value summary in fixed order: candidate-present
   indicator, component count, total candidate-area fraction, largest-component
   area fraction, mean normalized component area, component-area standard
   deviation, area-weighted mean circularity, area-weighted mean eccentricity,
   area-weighted mean solidity, normalized radial distance from the cell
   center, and normalized spatial dispersion. Define deterministic zero values
   for images with no valid candidate component and deterministic failure or
   quarantine behavior for malformed images.
3. **GLCM texture:** convert the same 64 by 64 classical input to grayscale and
   uniformly quantize the fixed 0-to-255 range to 16 levels. For foreground-to-
   foreground pixel pairs only, form symmetric normalized gray-level
   co-occurrence matrices at distances 1, 2, and 4 pixels and directions 0,
   45, 90, and 135 degrees. At each distance, average across directions for
   contrast, dissimilarity, homogeneity, energy, and correlation. Append the
   results in distance order for a 15-value block and a 1,853-value experiment
   vector. Background pairs must be excluded rather than represented as
   black-to-black texture. Angular second moment is excluded because it is
   deterministically redundant with energy.

The dataset partitions, selected reference classifier, tuning procedure,
random seed, and metrics must remain constant. Ablation is performed only with
the classical classifier selected by the baseline advancement rule and is not
repeated for the other two families. This is a two-stage design: Stage 1
compares all classical families equally on the common baseline, while Stage 2
asks whether additional handcrafted features improve the strongest evaluated
baseline classical pipeline. Ablation findings apply only to the selected
classifier and must not be generalized to the other families.

### Feature-retention rule

Compare every addition with the baseline using the same training patients and
the same five `StratifiedGroupKFold` folds. Express metric changes as absolute
differences, addition minus baseline. An addition becomes provisionally
eligible only when all of the following grouped-CV conditions hold:

1. mean Parasitized recall difference is at least `+0.010`;
2. mean F1 difference is at least `-0.005`;
3. mean precision difference is at least `-0.010`; and
4. recall improves in at least three of the five corresponding folds.

Train each provisionally eligible variant on the complete training partition
and compare it with the baseline on the fixed validation partition. Retain it
only when validation recall improves above zero, validation F1 difference is
at least `-0.005`, and validation precision difference is at least `-0.010`.
Classify each experiment as `retained`, `not retained`, or `inconclusive`; use
`inconclusive` only for a documented validity problem such as systematic
feature-extraction failure. A negative or negligible performance result is
`not retained`, not an inconclusive experiment.

### Combining retained additions

If no addition is retained, keep the 1,838-value baseline. If exactly one is
retained, use that baseline-plus-addition representation. If two or three are
retained, concatenate all retained blocks into exactly one combined candidate;
do not exhaustively search every feature subset. If all three are retained,
the combined vector contains 2,160 values in fixed order: the 1,838-value
baseline, 296-value spatial LBP/HSV block, 11-value morphology block, and
15-value GLCM block.

Evaluate the combined candidate using the same patients, folds, selected-
classifier protocol, model-specific scaling rule, and metrics, and compare it
against the strongest retained individual representation. The combination
replaces that individual only if it satisfies the same grouped-CV and
validation retention thresholds above, including at least a `+0.010` mean
grouped-CV recall gain relative to that individual.

Rank retained individual candidates by highest mean grouped-CV Parasitized
recall; candidates within `0.005` absolute recall are ordered by higher F1,
then higher precision, then lower recall variability, then fewer added
features. Feature inclusion and combination decisions must not use the held-out
test set. There is no feature-specific ensemble or voting step.

## Stage 3: optional patient-cluster bootstrap

Only if time remains after Stage 2, add the patient-cluster bootstrap described
under research framing. It supplements the required recall/F1 comparison with
uncertainty intervals; it does not replace the metrics, reopen model or feature
selection, or authorize repeated test-set model development. First freeze every
pipeline and produce its single final held-out prediction set; then resample
canonical test patients and their already-generated predictions as intact
clusters. Do not retrain, retune, or choose models during bootstrap analysis.

## Deferred conditional and implementation settings

The experimental design is complete. The following values are deliberately
deferred because they require an approved measurement or are needed only if an
optional stage is reached:

1. hardware-dependent CNN device package versions and batch size;
2. the numerical HSV limits, relative-value rule, minimum component size, and
   any malformed-image quarantine details for the candidate-region extractor,
   which require the prescribed training-only mask audit;
3. if the optional patient-cluster bootstrap is reached, its resample count and
   confidence-interval construction method.

There is no adviser-imposed calendar deadline for ablation. Instead, the scope
gate occurs when the complete baseline reaches the completion gate above and
before the held-out test set is opened: continue to optional ablation only if
the team has sufficient time and a stable baseline. This procedural gate is
locked even though no calendar date is currently assigned.

The SVM search protocol is no longer an open decision. Its executable
configuration contract has been migrated together with the shared classical
feature representation, model-specific scaling and searches, and native-score
boundaries. This record remains the modeling source of truth for subsequent
implementation work.

## Required repository migration

The active documentation, model identity/leakage, preprocessing, classical
feature/search, native-score, trusted-artifact, compatibility-fingerprint, and
one-model dashboard contracts have been migrated. The artifact registry limits
metadata to predefined behavior: each classical artifact identifies its own
feature-set fingerprint source alongside the locked preprocessing/split/package
identities, while CNN artifacts identify
the deterministic transform, split/package identities, and an allowlisted
backbone. `docs/specifications/post-consultation-roadmap.md` records the
completed Phase 1 gate and owns implementation-phase progress.

The next work is the shared preprocessing foundation. No legacy executable
assumption may be treated as current modeling authority.
