# Tracked experiment evidence

This directory contains reviewed, immutable experiment outputs that are small
enough to version with the source code. Mutable checkpoints, feature caches,
datasets, and trained model binaries remain outside Git under their configured
generated-data paths.

## Phase 10 final refit

`phase10_final_refit_progress.json` records the completed, test-sealed final
refit with status `complete_pending_test`. It binds the run to manifest
fingerprint
`88df862ab34bc366f685fcb88410698093e5366077a8fe77eb41108b4a64221f`,
split fingerprint
`ca59c62b189155f766a648818966c8c3691d17c9cbc7b88a21c1a82051947320`,
and the 23,462-row training-plus-validation fit-ID fingerprint
`d853e6c7a39ad6f113654c6a1bf2d00872a6e52b17c4a7713bca3ba69bb94a67`.
The run fitted 19,305 training rows and 4,157 validation rows; it fitted and
opened zero test rows.

The final classical candidates are `gaussian_naive_bayes-06`,
`random_forest-22`, and `svm-rbf-12`. The final EfficientNetB0 refit used seed
42, seven Stage-1 epochs, twenty Stage-2 epochs, augmentation across the
combined fit rows, and no validation-driven early stopping. The authenticated
local artifact checksums are:

- GNB: `7db23f9b21c0083b26086a88478f8109c5df1f75015ee353206c58329c2761ce`;
- Random Forest: `54d8ae5e442b7bac606807b75bb90557f3cd5ec37949f467b4889dac5c1fc4e4`;
- SVM: `1f3e7ba1cf7050f943ad72e3e168e45d580ebac767725aa1b45490038b6d2a99`;
- CNN: `94fe668cb7e84757041bee9c67db61c294972b540b5004675855673474d04565`.

The model binaries and metadata remain ignored local files under
`models/final/`. The tracked progress ledger has SHA-256
`92c798d5438d34fd34fecc6b9a49632c1f382f06f1d07af0695b41c6c0ee7949`.
No held-out test prediction or metric is present in this evidence.

## Phase 8 scope-gate decision

The scope gate closed on 2026-11-19 without opening the held-out test
partition. The remaining project schedule was judged insufficient for the
optional selected-classical feature ablation in Phase 9 while still protecting
the required final refits, one-time test evaluation, and capstone evidence.
Phase 9 is therefore intentionally skipped. The existing baseline feature
scope, selected candidates, preprocessing contracts, and native decision rules
advance unchanged to Phase 10. No new experiment was run and no validation or
test outcome was used to expand or revise the baseline; the gate decision was
schedule-based, and the test partition remained sealed.

## Phase 5 classical grouped search

`phase5_classical_search_results.json` is an exact snapshot of the completed
`data/processed/classical_search_results.json` checkpoint. It records all 58
locked candidates and all 290 fits over the same five authenticated grouped
training folds:

- 7 Gaussian Naive Bayes candidates;
- 30 seeded Random Forest candidates; and
- 21 SVM candidates.

The search completed with no failed folds. Its 80 warning records are the same
scikit-learn `FutureWarning` emitted by the RBF-SVC fits; they are retained as
experiment evidence. Validation and sealed-test results are not present.

The run started at `2026-10-27T14:43:24.201314+00:00` and completed at
`2026-10-30T11:01:56.512728+00:00`. It was resumed eight times. The artifact
records two execution source fingerprints because checkpoint/resume progress
support changed during the run; the authenticated manifest, split, feature
cache, fold assignment, candidate plan, and package environment identities
remained fixed. The subsequently tightened runner now rejects future resume
attempts when the current source identity differs from the checkpoint source.

The companion `.sha256` file authenticates copies of the JSON stored or
transferred outside Git.

The fail-closed Phase 5 evidence validator accepts this snapshot as complete and
internally consistent. The initial SVM rule narrowed the result to two exactly
tied RBF candidates: `svm-rbf-12` (`C=10`, `gamma=0.01`) and `svm-rbf-16`
(`C=100`, `gamma=0.01`). Their mean recall, mean F1, and recall variability are
identical. The documented 2026-11-06 protocol clarification added ascending
canonical parameters as the final same-branch tie-breaker, selecting
`svm-rbf-12` without consulting validation or sealed-test evidence. The decision
is recorded in `phase5_svm_selection.json` with a companion SHA-256.

## Phase 5 classical selection

All seven GNB candidates were exactly tied on grouped-CV recall, F1, and recall
variability. The locked training-only benchmark in
`phase5_gnb_selection_benchmark.json` refit them on 19,305 training rows and
timed the same deterministic stratified 128-row sample using shuffled candidate
order. It passed 0 validation and 0 test rows to fitting or timing. The rule
selected `gaussian_naive_bayes-06` (`var_smoothing=1e-7`) by the lowest measured
mean latency; it also produced the smallest serialized artifact. The latency
lead was smaller than observed round-to-round timing variation and must not be
presented as a meaningful general speed advantage. The reviewed record retains
the deterministic sample fingerprint and partition counts but redacts the 128
individual image identifiers; its postprocessing block binds that privacy-only
change to the original benchmark artifact hash.

`phase5_classical_selection.json` freezes `gaussian_naive_bayes-06`,
`random_forest-22`, and `svm-rbf-12`. Under the training grouped-CV
cross-family rule, SVM advances to the optional ablation decision. Validation
and held-out test evidence were not consulted. Each record has a companion
SHA-256 file.

## Phase 5 frozen classical validation

`phase5_classical_validation.json` authenticates the frozen manifest, split,
feature cache, complete search record, and selection chain before fitting. It
fits only `gaussian_naive_bayes-06`, `random_forest-22`, and `svm-rbf-12` on all
19,305 training rows, evaluates the 4,157 validation rows under native decision
rules, and records zero test rows used for fitting or scoring. The report
contains recall, precision, F1, accuracy, balanced accuracy, specificity,
ROC-AUC, confusion-matrix counts, native score semantics, timing, package and
source provenance, and the unchanged advancing SVM identity.

The predeclared diagnostic rule is report-only: a one-class predictor is
`degenerate`; otherwise specificity below `0.10` or predicted-positive rate
above `0.90` is `severely_positive_biased`. GNB and Random Forest were not
flagged. SVM was severely positive-biased, with recall `1.0000`, specificity
`0.1198`, precision `0.5241`, F1 `0.6877`, and `93.91%` positive predictions.
This result does not authorize threshold tuning, candidate replacement, or a
change to classical advancement.

The report records one interrupted earlier process attempt. That attempt wrote
no artifact and exposed no metric to a decision-maker, but its in-memory model
completion is unknown; the completed run may therefore have recomputed some
validation predictions. The disclosure preserves the audit trail rather than
describing the completed report as the only possible computational access.
The companion SHA-256 is
`088919699d25eb791185820191a7e55be000733e2856460268bc4292b62b1941`.

## Phase 10 final-evaluation preparation

`phase10_final_evaluation_contract.json` records the prepared final evaluation
protocol, exact existing refit counts and dataset/split/fit-membership identities,
and separately pinned SHA-256 identities for each final model and metadata file.
It authenticates the recorded configuration and completed refit ledger too.
These are preparation records, not final-test results.

The preflight leaves the manifest and test partition unopened. Its checksum binds
the contract, source, environment, and manifest file statistics. The authorized
command reserves one local `phase10_final_evaluation/` directory before reading
labels and authenticates exact membership before inference. That directory holds
the immutable opening record, membership, per-model JSONL predictions, primary
summary/checksum, and separate fresh-process verification evidence. It remains
excluded from Git; inspect and preserve it locally. An interruption must never be
hidden by deleting the directory and rerunning. Full commands and interpretation
are in the repository README.

## Phase 10 final-evaluation completion

**Required gate met; closeout recorded on 2026-11-24 (Asia/Manila).** The primary
evaluation ran on 2026-11-23 from 23:33:07 to 23:41:47 local time. Each frozen
final pipeline consumed the same 4,096 test images, after fitting on the 19,305
training plus 4,157 validation rows. No test row was fitted. Selection,
preprocessing, features, CNN configuration, and native decision rules were
unchanged after test access.

The aggregate machine-readable record is
[`phase10_final_evaluation_completion.json`](phase10_final_evaluation_completion.json).
It preserves the measured metrics, confusion counts, timing, artifact sizes,
artifact identities, execution source fingerprint, and checksums of the local
primary and replay evidence. Closeout checked those checksums without repeating
inference or computing a new test evaluation.

Displayed percentages use two decimal places with half-up rounding; the JSON
record retains the original full-precision measured values.

| Model | Recall | Precision | F1 | Specificity | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| GNB | 70.20% | 74.91% | 72.48% | 76.74% | 73.47% | 0.8084 |
| Random Forest | 91.41% | 96.53% | 93.90% | 96.75% | 94.08% | 0.9821 |
| SVM | 99.85% | 54.63% | 70.63% | 17.97% | 58.91% | 0.7883 |
| CNN | 91.56% | 95.49% | 93.48% | 95.73% | 93.64% | 0.9837 |

Confusion counts use `Parasitized = 1` as the positive class. Latency below is
the measured mean of the primary single-image test pass, including canonical
decoding/preprocessing and native prediction, excluding file I/O and hashing.
All inference used CPU; Torch used one thread. Separate configured latency
repetitions used generated images only and remain in the aggregate record.

| Model | True negatives | False positives | False negatives | True positives | Mean latency (ms) | Artifact bytes |
|---|---:|---:|---:|---:|---:|---:|
| GNB | 1,580 | 479 | 607 | 1,430 | 3.16 | 98,648 |
| Random Forest | 1,992 | 67 | 175 | 1,862 | 52.21 | 2,378,957 |
| SVM | 370 | 1,689 | 3 | 2,034 | 47.52 | 302,646,561 |
| CNN | 1,971 | 88 | 172 | 1,865 | 11.22 | 16,327,678 |

The SVM's high recall accompanies many false positives and low specificity,
consistent with its earlier validation behavior. Random Forest and CNN show
similar recall, with different false-positive counts and measured latency.
These are descriptive comparisons of the frozen lineup, not authorization to
replace the training-selected candidate or tune a threshold. Native scores are
uncalibrated and their magnitudes must not be compared between families.

The primary process (PID 16696) and fresh replay process (PID 7748) share
preflight checksum
`223f083d71a67702f1cf975864fe9aedc6b344b73c2196185ec93eecb0da6ad2`.
The replay verified four models and 4,096 records per model, requiring identical
IDs, labels, decisions, and score semantics, with native-score absolute
tolerance `1e-6`. The primary summary intentionally retains its immutable
`primary_complete_pending_replay` status; the separate verified replay and
aggregate completion record establish completion.

Per-image JSONL predictions, membership, ROC arrays, false-negative/positive IDs,
primary summary/checksum, and replay records remain local under
`phase10_final_evaluation/`, excluded from Git. Preserve that reserved directory.
The original refit ledger, prepared contract, and artifact metadata retain their
historical lifecycle fields and checksums.

**Optional patient-cluster bootstrap: deferred, not run.** Prioritize Phase 11
evidence and release. No bootstrap confidence intervals, significance claim, or
uncertainty-based ranking is reported. Any future uncertainty analysis must use
the fixed saved patient-cluster predictions without new inference, fitting,
threshold selection, or model reselection. The system remains an educational
research prototype, not a diagnostic system.

## Post-evaluation descriptive patient-cluster bootstrap

**Completed 2026-12-04 (Asia/Manila), separately from the original evaluation.**
The deferral above describes the historical Phase 10 closeout. That completion
record, its checksum, lifecycle metadata and local primary/replay records remain
unchanged. The new analysis uses only authenticated saved predictions and
manifest membership; no model loading, fitting, inference or replay was needed.

See [`phase10_patient_bootstrap_2026-12-04.md`](phase10_patient_bootstrap_2026-12-04.md)
for all four pipelines' observed metrics and approximate marginal 95% intervals,
interpretation and verification. The companion JSON/SHA-256 preserve full
precision and provenance. The [fixed protocol](../../docs/specifications/patient-cluster-bootstrap.md)
specifies 10,000 unstratified canonical-patient resamples, PCG64 seed 42,
pooled cell metrics, percentile intervals and undefined-metric handling.
Every metric was defined in all draws. The 29-patient sample limits estimation;
the analysis excludes retraining variability and makes no superiority,
significance, model-ranking or clinical-generalization claim. Aggregate
replicates/source snapshots remain local under ignored `patient_bootstrap/`.
