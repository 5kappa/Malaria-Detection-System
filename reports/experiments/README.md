# Tracked experiment evidence

This directory contains reviewed, immutable experiment outputs that are small
enough to version with the source code. Mutable checkpoints, feature caches,
datasets, and trained model binaries remain outside Git under their configured
generated-data paths.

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
