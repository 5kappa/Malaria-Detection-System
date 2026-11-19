# Tracked experiment evidence

This directory contains reviewed, immutable experiment outputs that are small
enough to version with the source code. Mutable checkpoints, feature caches,
datasets, and trained model binaries remain outside Git under their configured
generated-data paths.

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
