# Model cards: frozen four-pipeline comparison

Prepared: 2026-11-24. These cards describe the evaluated configurations, not all
possible models in each family. This is educational research, not a diagnostic
system. The cards summarize saved evidence; no model was fitted, deserialized,
or run on images while preparing them.

## Shared scope and evidence

Each pipeline classifies one segmented cell image as `Uninfected` (0) or
`Parasitized` (1, the positive class). Full-slide interpretation, species
identification, parasite counting, arbitrary photographs, and patient diagnosis
are outside the intended use. Input decoding does not detect whether a valid
photograph is actually a blood-cell image. See the [dataset card](dataset-card.md)
for provenance, grouping, and external-validity limits.

The fixed split contains 19,305 training, 4,157 validation, and 4,096 test images.
Patients and exact-duplicate components do not cross partitions. Final artifacts
fit all 23,462 training-plus-validation images, with zero test images fitted.
All four frozen final pipelines used the same 4,096-image primary evaluation;
the separate fresh-process replay verified saved decisions and native scores
within absolute tolerance `1e-6`. Optional feature ablation was skipped. These
are the required baseline pipelines, not optimized-feature variants.

Evidence has different roles:

- Classical candidates and the advancing classical family were selected using
  training-only grouped cross-validation and the locked tie-break rules.
- Development validation is diagnostic evidence for training-only classical
  fits and the reviewed CNN stability runs. It does not evaluate the final refits.
- Final-test results below describe the frozen lineup. They do not authorize
  another candidate, backbone, feature set, or threshold choice.

| Model | Development validation recall | Development validation F1 |
|---|---:|---:|
| GNB | 0.7507 | 0.7526 |
| Random Forest | 0.9575 | 0.9619 |
| SVM | 1.0000 | 0.6877 |
| CNN, reviewed seed 42 | 0.9541 | 0.9573 |

The classical values come from [Phase 5 validation](../reports/experiments/phase5_classical_validation.json).
The CNN row describes the reviewed development seed-42 checkpoint, not a seed
selected for favorable performance; see [Phase 6 review](../reports/experiments/phase6_cnn_stability_review.json).

## Card 1: Gaussian Naive Bayes

- Model key: `gaussian_naive_bayes`; frozen candidate: `gaussian_naive_bayes-06`.
- Representation: shared safe decoding/EXIF orientation/RGB conversion,
  aspect-preserving black padding and 64 by 64 resizing, then the locked
  1,838-value HOG/LBP/HSV vector. No PCA.
- Learned preprocessing: `StandardScaler` inside each training CV fold; fitted
  again on the final train-plus-validation rows with the selected classifier.
- Frozen parameter: `var_smoothing=1e-7`.
- Selection: the seven GNB candidates tied on grouped-CV selection metrics. The
  predeclared training-only latency/artifact benchmark selected this candidate;
  the small latency lead was below observed timing variation and is not a robust
  hardware-independent performance claim.
- Output: native `positive_class_probability` for Parasitized; class prediction
  uses the estimator's native class comparison, not a newly tuned threshold.
- Local artifact: `models/final/gaussian_naive_bayes/pipeline.joblib`, with adjacent
  `metadata.json`; size at final evaluation: 98,648 bytes.

Final interpretation: this configuration missed 607 of 2,037 parasitized test
cells and produced 479 false positives. Its small artifact does not compensate
for these errors as a clinical claim. The study does not isolate whether feature
representation, distributional assumptions, or another mechanism caused them.

## Card 2: Random Forest

- Model key: `random_forest`; frozen candidate: `random_forest-22`.
- Representation: the same 64 by 64 preprocessing and 1,838 HOG/LBP/HSV values
  as the other classical models. Features remain unscaled; no PCA.
- Frozen parameters: `n_estimators=200`, `max_depth=30`, `max_features=None`,
  `min_samples_split=5`, `min_samples_leaf=2`, and `class_weight=None`.
- Selection: the winner of the locked 30-candidate seeded, grouped training-CV
  search. Test performance did not select or replace it.
- Output: native `positive_class_probability` for Parasitized and the estimator's
  native class comparison; scores are not calibrated diagnostic probabilities.
- Local artifact: `models/final/random_forest/pipeline.joblib`, with adjacent
  `metadata.json`; size at final evaluation: 2,378,957 bytes.

Final interpretation: 175 false negatives and 67 false positives. Its test F1
and specificity are numerically higher than the CNN's in this comparison, while
the CNN has slightly higher recall. No uncertainty intervals or significance
test establish superiority, and these observations do not revise the original
training-only advancement decision.

## Card 3: RBF Support Vector Machine

- Model key: `svm`; frozen candidate: `svm-rbf-12`.
- Representation: the same 64 by 64 preprocessing and 1,838 HOG/LBP/HSV values.
  `StandardScaler` is fold-local during CV and refitted with the final classifier;
  no PCA.
- Frozen branch and parameters: RBF SVC, `C=10`, `gamma=0.01`.
- Selection: the locked SVM training-CV rule selected the RBF configuration;
  an exact same-branch tie used a documented training-CV-only canonical-parameter
  tie-break. The recall-first cross-family training rule advanced this SVM as
  the classical reference. Neither validation nor test results changed that choice.
- Output: uncalibrated `decision_margin`; the frozen native decision boundary
  is `0.0`. A margin is not a probability and is not comparable in magnitude to
  another family's score.
- Local artifact: `models/final/svm/pipeline.joblib`, with adjacent `metadata.json`;
  size at final evaluation: 302,646,561 bytes.

Final interpretation: 2,034 true positives and only 3 false negatives accompany
1,689 false positives and only 370 true negatives. The classifier predicted
Parasitized for **3,723 of 4,096** test cells; it was strongly positive-biased,
not constant-positive. Recall alone hides its low specificity and precision.
The validation report had already exposed severe positive bias; this limitation
was reported without reselection or threshold tuning.

## Card 4: transfer-learned EfficientNetB0

- Model key: `cnn`; backbone: `efficientnet_b0`, initialized from
  `EfficientNet_B0_Weights.IMAGENET1K_V1` with a one-logit classification head.
- Input: RGB, aspect-preserving black padding and 128 by 128 resizing, then the
  frozen Torchvision normalization; tensor shape `[3, 128, 128]`. It does not
  consume the handcrafted classical feature vector.
- Development: EfficientNetB0 was preselected. ResNet50 was examined only for
  hardware feasibility, not as a predictive test-set competitor. Stability runs
  used seeds 42, 43, and 44 with development validation-loss early stopping.
- Final protocol: seed 42; 7 Stage-1 epochs training the classification head at
  learning rate `1e-3`, followed by 20 Stage-2 epochs training the final feature
  stage and head at `1e-5`. Epoch counts are median best epochs from the stability
  protocol; final refitting has no early stopping or validation-based selection.
- Optimization: one-logit BCE loss, AdamW, weight decay `1e-4`, batch size 8,
  DirectML training. Horizontal/vertical flips and 90-degree rotations apply only
  to fitting images, including train-plus-validation rows during final refitting.
- Output: one sigmoid conversion gives the uncalibrated `sigmoid_probability`;
  the frozen positive-class boundary is `0.5` (inclusive).
- Local artifact: `models/final/cnn/weights.pt`, a trusted weights-only state
  dictionary, with adjacent `metadata.json`; size at final evaluation:
  16,327,678 bytes. Inference reconstructs the architecture offline using the
  saved weights; it does not require downloading pretrained weights at runtime.

Final interpretation: 172 false negatives and 88 false positives. These results
describe the frozen seed-42 final refit; they are not the mean of the three
development runs. Repeated-seed stability does not establish cross-site
generalization. Source geometry/padding and acquisition conditions remain
potential shortcut signals, as documented in the dataset card.

## Saved final-test results

All metrics refer to the same 4,096 test images: 2,037 Parasitized and 2,059
Uninfected from 29 canonical patients. Values are rounded to four decimal places;
full precision remains in the [completion record](../reports/experiments/phase10_final_evaluation_completion.json).

| Model | Recall | Precision | F1 | Specificity | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| GNB | 0.7020 | 0.7491 | 0.7248 | 0.7674 | 0.7347 | 0.8084 |
| Random Forest | 0.9141 | 0.9653 | 0.9390 | 0.9675 | 0.9408 | 0.9821 |
| SVM | 0.9985 | 0.5463 | 0.7063 | 0.1797 | 0.5891 | 0.7883 |
| CNN | 0.9156 | 0.9549 | 0.9348 | 0.9573 | 0.9364 | 0.9837 |

| Model | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| GNB | 1,580 | 479 | 607 | 1,430 |
| Random Forest | 1,992 | 67 | 175 | 1,862 |
| SVM | 370 | 1,689 | 3 | 2,034 |
| CNN | 1,971 | 88 | 172 | 1,865 |

The primary test pass ran on CPU with Torch using one thread. Its recorded mean
latencies include decoding, preprocessing, feature extraction where applicable,
and native prediction, but exclude file I/O and hashing: GNB 3.16 ms, Random
Forest 52.21 ms, SVM 47.52 ms, CNN 11.22 ms. These are workstation-specific
single-pass observations. Separate synthetic repetitions are saved in the same
completion record; dashboard samples are not a replacement benchmark.

## Provenance, deployment, and limits

The selected metadata files were checked against their SHA-256 pins in the
completion record during card preparation. Their declared model checksums and
fit counts agree with that record. Model bytes were not deserialized or rerun.
The completion record contains each artifact/metadata pair's exact checksum;
configuration, fit-ID, dataset, and split identities remain bound to it.

Saved metadata retains historical profile `final_refit_pending_test` and an
evaluation-evidence scope of `none`. This records publication time, not current
evaluation status. The separate completed evaluation and verified replay establish
completion. Rewriting metadata to change its historical lifecycle would change
its checksum. Trusted fixed-path loaders and the dashboard fail without fallback
on missing or incompatible final artifacts; the dashboard also checks saved
evaluation bindings before accessing its model cache.

All four native scores are uncalibrated and must not be interpreted as clinical
confidence or compared numerically across families. The original evaluation
reported no bootstrap intervals. Separate
[descriptive patient-cluster intervals](../reports/experiments/phase10_patient_bootstrap_2026-12-04.md)
were computed on 2026-12-04 from saved predictions only; no significance or
superiority claim is made. Cells from the same patient are
dependent, and there is no recorded external clinical validation. Additional
user-reported held-out-image access and the limits of manual/fresh-environment
verification are disclosed in the [QA record](quality/phase11-manual-qa-2026-11-24.md).
No evaluation observation in preparing these cards changed the frozen pipelines.

Authoritative references: [configuration](../configs/pipeline.json),
[classical selection](../reports/experiments/phase5_classical_selection.json),
[CNN stability review](../reports/experiments/phase6_cnn_stability_review.json),
[final completion](../reports/experiments/phase10_final_evaluation_completion.json),
and [experiment index](../reports/experiments/README.md#phase-10-final-evaluation-completion).
The shared roadmap owns release gates; these cards describe the saved models.
