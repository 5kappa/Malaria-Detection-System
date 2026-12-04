# Post-evaluation descriptive patient-cluster bootstrap

Protocol fixed on 2026-12-04 (Asia/Manila), before bootstrap draws. Executable
settings live in `configs/patient_bootstrap.json`. This separately authorized
analysis describes uncertainty for each of the four frozen pipelines. It does
not test superiority, rank models, change a pipeline, or reopen inference.

## Question and target

How does each pipeline's pooled cell-level held-out performance vary when
patients are resampled, conditional on its fitted model and saved predictions?
Recall and F1 are primary; precision, specificity, balanced accuracy and ROC-AUC
are supporting descriptive intervals. The original observed accuracy and
confusion counts are authenticated too, but do not receive bootstrap intervals.

Each draw samples 29 canonical patients uniformly with replacement from all
29 test patients. Every cell of a selected patient receives that patient's
selection multiplicity. Repeated patients are retained repeatedly; omitted
patients contribute zero. Recompute pooled metrics using these weights, rather
than averaging patient metrics. Larger patient cell contributions carry more
weight; recall specifically weights positive cells. Total cells vary by draw.
These remain cell-level outcomes, not patient diagnoses.

The 22 positive-cell-contributing and seven negative-only patients are not
stratified. Their sampled mixture can vary: this targets variation in the
empirical patient mixture rather than conditioning on fixed cohort counts.
It does not restore population prevalence; the selected dataset and its cell
collection process still constrain precision and F1. Cohort-stratified results
would answer a different conditional question and will not be tried afterward.

## Fixed numerical rules

- 10,000 draws, seed 42, explicit NumPy `Generator(PCG64(42))`.
- Sort canonical patient IDs ascending before drawing. Use the same draws for
  every model for reproducibility; compute no paired differences or tests.
- Marginal 95% percentile intervals: 2.5th and 97.5th percentiles using NumPy
  `quantile(method="linear")`. These are not simultaneous coverage intervals.
- Recall is TP/(TP+FN); precision TP/(TP+FP); F1 2TP/(2TP+FP+FN);
  specificity TN/(TN+FP); balanced accuracy averages recall and specificity.
  ROC-AUC uses saved native scores, weighted by patient selection multiplicity,
  with half credit for ties. No threshold or score transformation is learned.
- A zero denominator makes that metric undefined. ROC-AUC and balanced accuracy
  require both true classes. Do not replace undefined values with zero or redraw.
  Report valid/undefined counts per metric and take quantiles of valid draws;
  if fewer than two draws are valid, report null endpoints. Such intervals are
  conditional on metric availability and must disclose omissions.
- Record sample cell-count range, unique-patient-count range, and class-absence
  counts. Keep per-draw aggregate metrics locally for independent checking.
- Do not change methods, seeds or repetition counts in response to results.

## Authentication and publication

Before draws, pin the historical completion bytes, verify its contract and
local primary/replay evidence hashes, verify the prediction hashes, reconcile
every row's image identity, label, patient and leakage group against saved
membership and the fingerprint-authenticated full manifest/split, and reproduce
the original seven metrics and confusion counts. Verify score semantics and
finite values. Require one patient per leakage group and no manifest exact
duplicates; stop for a protocol amendment if this gate fails. Do not silently
substitute leakage groups for patients.

No raw images or model binaries are needed. A separate evidence-root argument
allows the isolated code checkout to read the original local evidence without
copying it. Write only into this worktree's new derived output directory;
refuse an existing output directory. Retain a pre-draw start record, protocol,
source bytes/hash, Git base and diff status, package/Python versions, input file
hashes, aggregate-only replicate CSV, completed report and output checksums.
Per-image/patient identities never enter tracked outputs. A reviewed copy of
the aggregate report may be tracked separately with its checksum.

Historical completion, lifecycle metadata, PIDs, fingerprints, archive manifests
and the original statements that bootstrap was not run remain unchanged.
Current documentation adds dated pointers to the new analysis.

## Interpretation limits

Only 29 patients support these approximate intervals. Correlated cells within
a patient motivate cluster resampling; the method still assumes the sampled
patients adequately represent independent sampling units for the target.
Shared acquisition effects across patients, a selected cohort, unequal cell
collection and lack of external validation are possible limitations. No
coverage guarantee follows from choosing 10,000 repetitions.

This analysis captures test-sample uncertainty conditional on fitted models.
It excludes retraining/selection variability, threshold tuning and external
clinical generalization. A confidence interval is not the probability that an
individual prediction is correct. Intervals touching a metric boundary, including
recall 1, do not establish perfect performance. No significance or superiority
claims are made. Educational research only; not a diagnostic system.

Numerical references: [SciPy bootstrap interval definitions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
and [NumPy quantile methods](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html).

## Reproduction

From a checkout containing this analysis and the pinned Python environment:

```powershell
$env:PYTHONPATH = 'src'
python -B -m malaria_detection.reporting.patient_bootstrap --evidence-root 'D:\Coding\ML\Malaria Detection System'
```

The evidence root must retain the original final-evaluation JSONL, membership,
primary/replay records, manifest CSV/metadata and tracked historical inputs.
The script reads those files only. It writes beneath the executing checkout at
`reports/experiments/patient_bootstrap/2026-12-04/`. To reproduce a completed run,
use a separate checkout with no derived run directory; preserve existing runs.
Do not delete historical evaluation reservations or run inference/replay.

The original execution used the existing environment's Python executable at
`D:\Coding\ML\Malaria Detection System\.venv\Scripts\python.exe` with code in
`D:\Coding\ML\malaria-bootstrap`. No dependencies were installed. The start
record captures Python and NumPy/scikit-learn/SciPy versions and hashes of the
exact executed source files, including uncommitted code. Source snapshots are
preserved locally beside that record; the Git base alone is not the new code.

Reviewable outputs are
[`phase10_patient_bootstrap_2026-12-04.md`](../../reports/experiments/phase10_patient_bootstrap_2026-12-04.md)
and its companion aggregate JSON/SHA-256. The ignored run retains the complete
aggregate replicate CSV and a checksum manifest. Neither tracked report exposes
individual cell/patient identities.

### Retiring the execution worktree

PR #36 merged the reviewed analysis at `8d58fe0` on 2026-12-05 (Asia/Manila).
The execution worktree is disposable only after its ignored run is preserved.
Retain the complete run under
`D:\Coding\ML\Malaria Detection System\reports\archives\patient-bootstrap-2026-12-04\run\`
and a second copy under
`D:\Coding\ML\Backup\patient-bootstrap-2026-12-04\run\`.
Keep the reviewed aggregate JSON/Markdown/SHA-256 beside each run, together with
a separate preservation receipt recording all relative filenames, byte counts
and SHA-256 hashes. Verify both copies against the source inventory and verify
the run's existing checksum manifest before removing the worktree. Both copies
are local on drive D; no independent-device backup is implied.

These are separate post-evaluation retention folders. Do not modify the earlier
179-member release archive, its backup/manifest, or original evaluation evidence.
The source snapshots and run/protocol/input hashes retain the exact execution
identity even after the checkout is removed. Reproduction still requires the
original excluded prediction and manifest inputs in the evidence root.
