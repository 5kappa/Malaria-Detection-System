# Descriptive patient-cluster bootstrap: 2026-12-04

Completed after final evaluation, using only saved predictions from the four
frozen pipelines. Values below are the original observed metric followed by its
approximate marginal 95% percentile confidence interval. No superiority tests,
pairwise differences, threshold changes or model reselection were performed.

## Recall and F1

| Pipeline | Parasitized recall (95% CI) | F1 (95% CI) |
|---|---:|---:|
| GNB | 70.20% (58.11%–81.19%) | 72.48% (60.14%–78.88%) |
| Random Forest | 91.41% (84.03%–97.19%) | 93.90% (89.59%–96.87%) |
| SVM | 99.85% (99.56%–100.00%) | 70.63% (53.12%–79.33%) |
| CNN (EfficientNetB0) | 91.56% (84.02%–97.32%) | 93.48% (89.22%–96.43%) |

## Supporting metrics

| Pipeline | Precision (95% CI) | Specificity (95% CI) | Balanced accuracy (95% CI) | ROC-AUC (95% CI) |
|---|---:|---:|---:|---:|
| GNB | 74.91% (58.24%–83.13%) | 76.74% (68.94%–83.45%) | 73.47% (68.32%–78.08%) | 0.8084 (0.7644–0.8472) |
| Random Forest | 96.53% (92.78%–98.13%) | 96.75% (95.23%–98.03%) | 94.08% (90.53%–96.95%) | 0.9821 (0.9692–0.9925) |
| SVM | 54.63% (36.19%–65.79%) | 17.97% (11.72%–24.80%) | 58.91% (55.81%–62.28%) | 0.7883 (0.7421–0.8284) |
| CNN (EfficientNetB0) | 95.49% (91.29%–97.27%) | 95.73% (94.30%–97.02%) | 93.64% (90.08%–96.52%) | 0.9837 (0.9722–0.9938) |

Percentages use half-up rounding to two decimal places; ROC-AUC uses four.
The companion JSON retains full precision. These intervals are descriptive
for each pipeline; their overlap or separation is not a model-ranking test.

## Method and measured diagnostics

- Fixed protocol: 10,000 patient resamples, PCG64 seed 42, percentile endpoints
  at 2.5%/97.5% with linear quantile interpolation.
- Resample 29 canonical patients with replacement. Each selected patient brings
  all saved cells, including repeated copies when selected repeatedly. The same
  patient draws are used for each pipeline; metrics pool cells rather than
  average patient metrics.
- Original cohort: 4,096 cells (2,037 positive; 2,059 negative), from 22
  positive-cell-contributing and seven negative-only patients. Sampling is
  unstratified, allowing this patient mixture to vary.
- Across the recorded draws: 2,415–6,597 cells and 13–25 distinct patients.
  Every draw contained both true classes. All 24 model/metric intervals used
  10,000 valid values; there were zero undefined values and no redraws.
- Exact canonical-patient and leakage-group membership was one-to-one; the full
  authenticated manifest contained no exact duplicates. No grouping substitution
  was needed. All original observed metrics and confusion counts matched.

## Interpretation

The recall intervals show substantial patient-sampling uncertainty despite
having thousands of cells. GNB recall spans 58.11%–81.19%; Random Forest
84.03%–97.19%; CNN 84.02%–97.32%. SVM recall spans 99.56%–100.00%, while its
specificity interval is 11.72%–24.80%. A recall endpoint of 100% reflects some
resamples omitting observed false-negative contributions, not proof of perfect
detection or individual prediction certainty. SVM remains strongly positive-biased.

These are approximate marginal intervals supported by only 29 patients. They
condition on the fitted models and saved predictions and exclude variability
from retraining or model selection. Unequal cell contributions, the empirical
patient/cohort mixture and shared acquisition effects constrain interpretation.
Precision and F1 reflect this selected dataset, not population prevalence.
Uncalibrated scores and the absence of external clinical validation remain
limitations. Educational research only; not a diagnostic system.

## Provenance and verification

- Execution: 2026-12-04T23:49:05.818833+08:00 to
  2026-12-04T23:50:20.934018+08:00.
- Git base: `db41c10334fe25df83367730b97ee665f94996ba`. Analysis source was uncommitted;
  exact source snapshots and hashes, protocol, package/Python versions and input
  hashes are preserved in the separate ignored run record. The base alone does
  not identify the new implementation.
- Environment: CPython 3.11.15, NumPy 2.4.6, scikit-learn 1.9.0, SciPy 1.17.1.
  Reused the existing environment; no installation was performed.
- 14 new synthetic tests passed; the full suite passed 2,093 tests with two
  previously known SVC deprecation warnings. Ruff and whitespace checks passed.
- Independent post-run verification recomputed every interval from the 40,000-row
  aggregate replicate CSV, reproduced the RNG multiplicity fingerprint and
  compared all six metrics on explicitly duplicated cell rows for draws 0, 17
  and 9,999 in every pipeline (12 resamples). All matched.
- All input/source/output checksums were checked. Historical primary/replay
  evidence, lifecycle fields, PIDs, fingerprints, archive and completion bytes
  remain unchanged. No raw images or models were loaded; no fitting, inference
  or replay ran. Existing full-suite tests used synthetic fixtures.
- Aggregate JSON SHA-256: `135af3b8e2d654733081e04af11696e5e7401a6a6ebd4b583481ea53f8a7e2fa`.
- Local derived records: `reports/experiments/patient_bootstrap/2026-12-04/`.
  The folder is ignored; it contains `started.json`, protocol/source snapshots,
  `replicates.csv`, `report.json` and `checksums.json`. Tracked outputs contain
  no per-image or patient identities.

Protocol, metric definitions and reproduction commands:
[patient-cluster-bootstrap.md](../../docs/specifications/patient-cluster-bootstrap.md).
The [historical completion](phase10_final_evaluation_completion.json) retains
its original bootstrap deferral and original checksum; this report is a
separate derived analysis, not a replacement final evaluation.
