# Machine-Learning and Product Safety

Read this file only for work involving data, splitting, features, training, evaluation, artifacts, image uploads, privacy, or medical-facing language.

## Experimental Validity

- Build and validate the dataset manifest before assigning splits.
- Derive one leakage component from connected canonical-patient and exact
  SHA-256 duplicate relationships. Keep every component within one holdout
  partition and one classical cross-validation fold.
- Treat the saved manifest as the partition source of truth.
- Fit scalers, feature selection, resampling, calibration, and other learned
  transformations only inside the appropriate training fold or training
  partition. PCA is not part of the locked baseline.
- Follow each predeclared model-family selection protocol. Use training grouped
  cross-validation and validation only for the decisions assigned to them;
  baseline decision thresholds are not optimized.
- Freeze the experimental protocol before evaluating the held-out test partition, and evaluate that test partition once for the final report.
- Never select a model from test performance or quietly relabel test evidence as validation evidence.
- Compare the four approved model families using the same saved leakage-safe
  partitions, positive class, and metric definitions. The classical families
  share the 1,838-value baseline; the CNN uses its separately documented tensor
  representation and training protocol.
- Report Parasitized recall, false negatives, precision, F1, specificity, false positives, balanced accuracy, ROC-AUC, and variability where applicable. Accuracy alone is insufficient.
- Treat native outputs as uncalibrated model scores, not confidence or
  diagnostic probability. Do not compare score magnitudes across model
  families.

## Reproducibility and Artifacts

- Centralize experiment settings in `configs/pipeline.json`; avoid hidden notebook-only parameters.
- Record random seeds, package versions, data/split fingerprints, feature or
  transform fingerprints, selected settings, native decision boundaries, and
  training duration.
- Reuse the same model-family preprocessing in batch training/evaluation and
  single-image inference.
- Invalidate cached features or artifacts when their schema, manifest,
  preprocessing, feature/transform configuration, shape, or expected feature
  count changes.
- Load only trusted local artifacts from fixed allowlisted paths: joblib
  pipelines for classical models and weights-only state dictionaries for the
  CNN. Never deserialize an uploaded or untrusted object.
- Keep raw data immutable and keep datasets, caches, and model binaries out of Git.

## Privacy and Medical Wording

- Keep images, predictions, and metrics local unless the user explicitly changes the product requirements and assesses the privacy implications.
- The application is for education and research only. It is not a medical device and must not diagnose, recommend treatment, or replace microscopy, laboratory confirmation, or clinical judgment.
- Display the educational-use disclaimer wherever predictions are shown.
- Do not describe a prediction as certainty. Present the selected model, measured context, limitations, and relevant held-out metrics.
- A Parasitized result may be highlighted, but its wording must remain non-clinical.

