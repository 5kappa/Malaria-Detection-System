# Manual Quality Checks

Read this file when verifying a completed feature or debugging a known issue.
Automated tests remain the first line of verification.

## Evidence rules

- State the behavior and expected result before running a check.
- Use the smallest representative dataset or quick mode during development.
- Record the command, configuration, environment, commit, and output location
  for expensive or final runs.
- Do not mark a check as passed without observed evidence.
- Do not open the held-out test partition to debug model, feature, or threshold
  choices.

## Milestone checks

### Configuration

- Valid configuration loads and resolves paths relative to the repository root.
- Exactly the four approved model keys are accepted.
- Classical and CNN preprocessing, search, artifact, and inference contracts
  reject missing, mixed, or unsupported settings.

### Dataset and splits

- All expected images are accounted for or discrepancies are reported.
- Corrupt and unsupported files are excluded and reported.
- Canonical-patient and exact-duplicate relationships produce deterministic
  `leakage_group_id` components.
- No leakage component crosses train, validation, test, or classical CV folds.
- Partitions are reproducible, exhaustive, disjoint, and approximately
  stratified without sacrificing source isolation.

### Preprocessing and features

- Batch and uploaded-image paths reuse the same deterministic model-family
  preprocessing.
- Classical inputs produce the canonical 64 by 64 RGB representation and the
  locked 1,838-value finite HOG/LBP/HSV vector.
- Foreground-only LBP and HSV histograms satisfy their normalization contracts.
- CNN inputs preserve aspect ratio through square black padding, resize to 128
  by 128, and use the selected official weight normalization.
- Training-only CNN augmentation is absent from validation, test, and inference.

### Training and evaluation

- GNB, Random Forest, and SVM reuse the same five leakage-component-grouped
  folds and their predeclared search procedures.
- Learned preprocessing is fitted only inside the permitted training fold or
  partition.
- CNN feasibility and EfficientNetB0 stability characterization use only the
  approved non-test protocol.
- CNN stability preflight opens one training and one validation batch, reports
  one-logit output compatibility, and opens no test image.
- Stability pause finishes the current epoch and records a readable paused
  status; resume preserves checksum-verified completed seeds, continues the
  active seed at its next epoch, and rejects source, environment, configuration,
  transform, manifest, split, or checkpoint drift.
- Cross-validation, validation, and held-out test evidence remain separately
  labeled.
- Parasitized recall, F1, precision, false positives/negatives, balanced
  accuracy, ROC-AUC, and variability are reported where applicable.
- Final test evaluation happens once after every final choice is frozen.
- Default final-evaluator preflight opens neither the CSV manifest nor raw
  images, and the exact reviewed preflight checksum is required for opening.
- A reserved final-evaluation directory blocks a second attempt even after
  interruption; existing per-image evidence is never overwritten or removed.
- Fresh-process replay compares the same saved IDs, native decisions and scores
  without computing another model-selection table; its own reservation is one-time.

### Artifacts and inference

- Classical `pipeline.joblib` and CNN weights-only `weights.pt` artifacts have
  compatible versioned metadata and fingerprints.
- A fresh process reloads each trusted artifact and reproduces saved predictions
  within documented tolerance.
- Untrusted or uploaded serialized objects are never loaded.
- Inference returns the selected model identity, predicted class, native score,
  score type, threshold or boundary, latency, and compatible metadata.

### Dashboard

Phase 11 interactive checks are **partially recorded** in the
[2026-11-24 user-reported QA record](phase11-manual-qa-2026-11-24.md), including
corrupt-upload rejection, recovery, and all four models working after an offline
Streamlit restart. A fresh Python 3.11 environment on the same machine also
produced predictions for all four models offline, according to the user; the
agent independently checked isolation, installed pins, and dependency consistency.
Additional manual inference on a held-out image is disclosed there. Remaining
coverage limits and the distinction from cross-machine portability are explicit.
The automated baseline passed 2,077 tests with two known SVC warnings; that result
does not establish that the manual checks below have passed. Record the actual
environment, checks performed, and observed outcomes when completing release QA.

- Exactly the four available approved models appear; one selected model runs
  per upload.
- Startup renders the selector and uploader without loading all four artifacts.
- Each selection uses its final pair under `models/final/<model_key>/`; the
  displayed training scope is `train_plus_validation`. The saved profile remains
  `final_refit_pending_test`, while separate completion evidence establishes the
  completed evaluation and verified replay.
- Valid PNG/JPG/JPEG uploads predict without retraining.
- Empty, corrupt, unsupported, and oversized uploads show readable errors.
- The result shows an uncalibrated native model score and never calls it
  confidence or diagnostic probability.
- Dataset-level recall/F1 context is visually distinct from the current image's
  prediction.
- Final-test recall/F1 and the 4,096-image count match the selected model in
  `reports/experiments/phase10_final_evaluation_completion.json`. Development
  validation results are explicitly historical and do not evaluate the final refit.
- Every prediction request authenticates completion evidence before cache access.
  Repeated requests may reuse the loaded model; each new image receives fresh
  preprocessing and prediction.
- Missing final artifacts, changed artifact/metadata/configuration bytes, or
  changed/incomplete completion evidence produce a readable error without a demo
  or alternative-model fallback, including after a model has been cached. Exercise
  corruption checks with synthetic fixtures or disposable copies; preserve frozen
  original artifacts and primary/replay evidence.
- Details identify native scores as uncalibrated, replay as verified, and bootstrap
  confidence intervals as not computed.
- In a clean environment with the pinned dependencies, trusted final artifacts,
  configuration, manifest files, and tracked reports available locally, all four
  selections predict with network access unavailable and no weight downloads.
  Use synthetic uploads or non-test examples; do not reopen the final-test
  partition or rerun its evaluation/replay for release QA.
- Educational/research-only and non-diagnostic wording remains visible.

