# Malaria Detection System

Source modules are organized into responsibility-based subpackages. Commands
below use their current implementation paths. Supported old command names remain
available through small CLI forwarders; see the
[compatibility inventory](docs/quality/source-refactoring-2026-12-05.md).

A local Streamlit capstone application for classifying segmented blood-cell images as Parasitized or Uninfected. The adviser-approved comparison covers three classical models using handcrafted features and one transfer-learned CNN.

## Project status

Roadmap Phases 1 through 8 are complete. The Phase 8 scope gate declined optional
feature ablation because the remaining schedule cannot support it, so Phase 9
is skipped. Phase 10 is complete:
the frozen GNB, Random Forest, SVM, and EfficientNetB0 pipelines were refitted on
training plus validation and evaluated once on 4,096 fixed test images. A
fresh-process replay verified all saved predictions. No final-test result changed
a pipeline. The required Phase 11 technical gate is met: the dashboard selects final-refit artifacts
for GNB, Random Forest, SVM, and CNN and displays checksum-bound saved final-test
recall/F1 alongside separately labeled historical development validation metrics.
Automated verification passed (2,079 tests, with two known SVC warnings).
Interactive and offline checks, including all four models in a fresh Python
environment on the same machine, are
[user-reported](docs/quality/phase11-manual-qa-2026-11-24.md); installed pins,
environment isolation, and dependency consistency were independently checked.
An archive pinned to accepted commit `6ad08f9` and a second local copy were
verified on 2026-11-25; see the
[closeout receipt](docs/quality/phase11-release-archive-2026-11-25.md) for scope,
checksums, and remaining QA limits. Closeout documentation merged through PR #35
at `677582a`; the descriptive bootstrap merged through PR #36 at `8d58fe0`.
The separately authorized patient-cluster bootstrap completed on 2026-12-04
using saved predictions only; see [the descriptive intervals](reports/experiments/phase10_patient_bootstrap_2026-12-04.md).
See [the measured final comparison](reports/experiments/README.md#phase-10-final-evaluation-completion)
and [aggregate completion evidence](reports/experiments/phase10_final_evaluation_completion.json).

## Dataset

The expected dataset location is:

```text
data/raw/cell_images/Parasitized/
data/raw/cell_images/Uninfected/
```

The current local dataset contains 27,558 images: 13,779 in each class. Raw data is intentionally excluded from Git.

## Approved model families

- Gaussian Naive Bayes
- Random Forest
- Support Vector Machine
- Convolutional Neural Network

## Planned model pipelines

The three classical models share a locked 1,838-value baseline: HOG (1,764), a foreground-only uniform-LBP histogram (26), and foreground-only HSV histograms (48), extracted from aspect-preserving, black-padded 64 by 64 RGB images. The CNN uses a separate 128 by 128 aspect-preserving, black-padded tensor path. ImageNet-pretrained EfficientNetB0 is the preselected CNN backbone; ResNet50 was retained only in the completed training-only hardware-feasibility record.

Parasitized recall is the primary model-selection metric, with F1 as the secondary metric. The manifest merges same-patient and exact-duplicate relationships into one `leakage_group_id`; both the fixed 70/15/15 partitions and the five classical cross-validation folds keep each resulting component intact.

## Environment setup

From this directory in PowerShell:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Before creating the environment, select a Python 3.11 interpreter in Visual Studio Code and confirm that `python --version` reports Python 3.11.x.

## Environment report

Record the Python runtime and package versions actually installed in the active environment:

```powershell
$env:PYTHONPATH = "$PWD\src"
$workstationName = $env:COMPUTERNAME.ToLowerInvariant()
python -m malaria_detection.reporting.environment_report --output "reports/environment.$workstationName.json"
```

The `--output` argument is required, and its parent directory must already exist. Workstation-qualified reports are ignored by Git through `reports/environment.*.json`; the tracked `reports/environment.json` reference report is not overwritten.

## Dataset manifest

Obtain the two official NLM patient-to-cell mapping CSVs separately and keep
the raw dataset immutable. Then generate the ignored local manifest and audit
sidecar from the repository root:

```powershell
$env:PYTHONPATH = "$PWD\src"
$mappingRoot = "C:\path\to\official-nlm-mappings"
python -m malaria_detection.dataset.manifest `
  --project-root . `
  --dataset-root data/raw/cell_images `
  --uninfected-mapping "$mappingRoot\patientid_cellmapping_uninfected.csv" `
  --parasitized-mapping "$mappingRoot\patientid_cellmapping_parasitized.csv" `
  --manifest-output data/interim/dataset_manifest.csv `
  --metadata-output data/interim/dataset_manifest.json `
  --verified-baseline-commit <full-commit-sha>
```

The command loads and validates `configs/pipeline.json`, enforces its configured
expected image count and exact mapping coverage, records SHA-256 identities,
merges patient and exact-duplicate relationships, creates the configured grouped
assignment using the configured random seed, and verifies that no patient,
duplicate group, or merged component crosses partitions. Treat the assigned test
partition as sealed until the authorized one-time evaluation. That evaluation is
now complete; preserve the existing assignment and saved results. Use `--config`
to select a different configuration path
relative to `--project-root`. Mapping row counts are recorded for auditing but
are not a separate acceptance constraint; exact filename coverage is decisive.
If the output manifest and sidecar already exist, regeneration is allowed only
when fingerprints recomputed from the existing manifest identity and
path-to-partition assignments match both the sidecar and the new result. A
changed manifest or split requires a separate controlled migration; the command
will not overwrite it. The CSV and JSON outputs must resolve to distinct,
non-nested filesystem paths.

## Classical feature cache

Each teammate should generate the ignored feature cache locally rather than
copying another workstation's cache. First complete the environment and dataset
manifest steps above. The following inputs must then exist at their configured
paths:

```text
configs/pipeline.json
data/interim/dataset_manifest.csv
data/raw/cell_images/Parasitized/
data/raw/cell_images/Uninfected/
```

From the repository root in an activated PowerShell environment, run:

```powershell
$env:PYTHONPATH = "$PWD\src"
$expectedManifestFingerprint = "88df862ab34bc366f685fcb88410698093e5366077a8fe77eb41108b4a64221f"
python -m malaria_detection.classical.feature_extraction `
  --project-root . `
  --config configs/pipeline.json `
  --manifest data/interim/dataset_manifest.csv `
  --cache-output data/processed/features.npz `
  --metadata-output data/processed/feature_metadata.json `
  --expected-manifest-fingerprint $expectedManifestFingerprint
```

The separately supplied fingerprint authenticates the manifest before any raw
image is opened. During extraction, every image's bytes and dimensions are
checked against that authenticated manifest. The command preserves manifest row
order, computes the configured 1,838-value classical vector for each image, and
writes the cache pair only after every row succeeds. It performs deterministic
feature extraction only—no model fitting or model selection occurs, so this
step does not use validation or test outcomes to influence a model.

A successful run creates these ignored local artifacts:

```text
data/processed/features.npz
data/processed/feature_metadata.json
```

For the frozen 27,558-image manifest, the authenticated loader must accept a
finite `float64` matrix with shape `(27558, 1838)`, with all manifest IDs and
labels in exact manifest order. The reference run took 5 minutes 11 seconds and
produced a 260.76 MiB compressed NPZ; runtime and compression size can vary by
workstation. Extraction currently has no checkpoint/resume mechanism, so rerun
the command from the beginning after an interruption. Temporary cache files are
cleaned up after an ordinary failure, and incompatible or incomplete cache
pairs are rejected when loaded.

## EfficientNetB0 stability training

Phase 6 uses the fixed manifest to train the same EfficientNetB0 protocol with
seeds 42, 43, and 44. Before the overnight run, execute the preflight from the
repository root. It authenticates the manifest, opens one training batch and
one validation batch, and performs one DirectML forward pass. It does not train
the model, write stability evidence, or open test images.

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.cnn.cnn_stability_runner `
  --preflight-only
```

After the preflight reports `"status": "ready"`, start the full run:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.cnn.cnn_stability_runner
```

The runner writes progress after every epoch and atomically updates
`reports/experiments/phase6_cnn_stability.json`. A completed seed receives its
own weights-only checkpoint in the same directory. Inspect progress from a
second PowerShell window with:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.cnn.cnn_stability_runner --status
```

Request a safe pause with:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.cnn.cnn_stability_runner --pause
```

The training process finishes its current epoch, saves the model, optimizer,
early-stopping history, best checkpoint, shuffle state, augmentation state, and
Torch random state, then exits with status `paused`. Resume with:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.cnn.cnn_stability_runner --resume
```

Resume authenticates the source, environment, configuration, manifest, split,
preprocessing, and completed checkpoint checksums. Completed seeds are skipped;
the active seed continues at the next epoch. `Ctrl+C` can also be recovered
from the most recent completed-epoch checkpoint, although `--pause` is the
preferred clean shutdown. Any identity drift fails closed instead of combining
incompatible runs. The held-out test partition is never loaded by this command.

## Phase 10 final refit

The final-refit runner authenticates the frozen classical candidates, reviewed
seed-42 CNN protocol, manifest and split identities, feature cache, and empty
final-output paths without opening an image. Run the preflight first:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.finalization.final_refit_runner `
  --preflight-only
```

Start a new final refit only when the preflight reports `"status": "ready"`:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.finalization.final_refit_runner --run
```

Resume an interrupted run, or authenticate an already completed run, with:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.finalization.final_refit_runner --resume
```

The fresh-run command refuses an existing progress ledger or final artifact.
An unfinished resume requires the recorded configuration, source, dataset,
split, fit-row, transform, and checkpoint identities to match. It continues
from the last authenticated completed epoch and can recover an interrupted
final publication. Once the ledger is complete, later source edits are treated
as historical drift: resume still requires every data and protocol identity to
match and verifies the final CNN bytes against the checksum committed by that
completed ledger. Neither path uses test rows for fitting. The tracked progress
ledger is
`reports/experiments/phase10_final_refit_progress.json`; the four trained model
binaries and their metadata remain ignored local artifacts under
`models/final/`. Their pinned identities and aggregate evaluation evidence are
recorded separately; completion does not authorize committing model binaries.

## Phase 10 one-time final evaluation

Status: **completed and replay-verified**. The commands below document the
executed protocol. The reserved output directory prevents another primary run
or replay; do not remove it to repeat test access. The original primary summary
retains `primary_complete_pending_replay` because it is immutable; the separate
`replay_verification/verified.json` and aggregate completion record establish
successful replay and Phase 10 completion.

From the repository root, inspect the current preflight:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m malaria_detection.finalization.final_evaluation_runner
```

After a run is reserved, this default command deliberately refuses another
opening; use the saved preflight and completion records for historical review.

This authenticates the completed refit ledger, frozen configuration, all four
artifact pairs and metadata, recorded partition counts, source code, and installed
environment. It authenticates the manifest's JSON metadata sidecar and checks
manifest file existence and file statistics without
opening the manifest, test labels, or images. Exact manifest identity, split
membership, leakage boundaries, and image checksums are authenticated after
authorization and before the corresponding predictions.

The prepared contract is
`reports/experiments/phase10_final_evaluation_contract.json`. Review the evaluator
and preflight before explicitly authorizing test access. Only after that
confirmation, use the exact `preflight_sha256` printed by the reviewed preflight:

```powershell
.\.venv\Scripts\python.exe -m malaria_detection.finalization.final_evaluation_runner `
  --open-test --preflight-sha256 '<reviewed preflight_sha256>'
```

The checksum binds the current protocol, artifacts, source, environment, and
manifest file statistics. A change requires a new preflight and authorization.
The command exclusively reserves
`reports/experiments/phase10_final_evaluation/` before loading labels. Existing
output directories block another opening, including after interruption. Never
delete the reservation to retry; preserve partial JSONL predictions and review
the recorded failure. The evaluator has no fit, tuning, threshold-selection,
candidate-selection, or resume mode.

Each model produces one primary prediction and native score per sorted test ID.
Predictions are flushed to disk individually. The immutable summary records
confusion counts, recall, precision, F1, specificity, balanced accuracy, accuracy,
ROC-AUC/curve, false-negative/positive IDs, artifact size, and per-image latency.
The configured 3 warmups and 30 latency repetitions use a generated image only;
the single test pass has its own latency measurements. The CPU inference path
uses the existing canonical single-image adapters and one Torch thread.

After successful primary evaluation, verify the saved predictions from a new
process with the same source, environment, configuration, and artifacts:

```powershell
.\.venv\Scripts\python.exe -m malaria_detection.finalization.final_evaluation_runner --verify-saved
```

This separate, once-only replay compares saved IDs, labels, decisions, score
semantics, and native scores (absolute tolerance `1e-6`). It makes no new model
decision and computes no new comparison metrics. Success is recorded in
`replay_verification/verified.json`; the primary summary remains immutable.
An interrupted or failed replay also remains reserved for review. All per-image
evidence stays local and is excluded from Git. Optional patient-cluster uncertainty
analysis can later use these fixed predictions without new inference or fitting.

Launch the dashboard with:

```powershell
streamlit run app/streamlit_app.py
```

The dashboard loads only the selected final-refit pair from
`models/final/<model_key>/`; missing or incompatible final artifacts produce an
error without a demo-model fallback. The cache hashes the same final pair.
Saved metadata retains its historical `final_refit_pending_test` profile.
The details panel labels validation figures as historical development-model
results, separate from the final refit. Final-test recall, F1, and image count
come from `reports/experiments/phase10_final_evaluation_completion.json`.
Before every prediction request, the dashboard checks the reviewed completion
checksum, completed evaluation/replay status, configuration, and selected
artifact/metadata identities, including when the model is cached. Evidence
mismatches stop the request without fallback. No evaluation or replay is rerun;
the dashboard retains the original point estimates. Separately derived
[patient-cluster intervals](reports/experiments/phase10_patient_bootstrap_2026-12-04.md)
are available for all four pipelines; they do not change dashboard decisions.

## Documentation

- `docs/dataset-card.md` describes the audited local data, patient grouping,
  fixed partitions, provenance caveats, intended use, and limitations.
- `docs/model-cards.md` documents the four frozen pipelines, selection versus
  validation/test evidence, final metrics, score semantics, and limitations.
- `docs/methodology.md` diagrams development, final evaluation/replay, and the
  dashboard's evidence-before-cache boundary.
- `docs/comparison-figures.md` explains regeneration, provenance, and limitations
  of the local PNG/SVG final-comparison exports.
- `docs/release-evidence.md` indexes verification results, local archive inputs,
  preserved historical identities, and the remaining release-finalization steps.
- `docs/quality/phase11-release-archive-2026-11-25.md` records the accepted
  source, verified archive/secondary copy, reviewer receipts, and closeout scope.
- `docs/project-overview.md` gives the concise, stable project identity and authority map.
- `docs/project-handoff.md` records the current verified state and immediate
  action.
- `prd.md` defines product scope, user stories, requirements, and acceptance criteria.
- `architecture.md` defines the data, training, artifact, inference, and UI design.
- `tasks.md` is the short checklist for the active phase only.
- `docs/specifications/modeling-direction.md` is the authority for the adviser-approved model lineup and experimental protocol.
- `docs/specifications/post-consultation-roadmap.md` is the single shared phase roadmap and records completion gates.
- `docs/specifications/post-consultation-conflicts.md` records legacy assumptions that must not be reintroduced.
- `docs/quality/manual-qa.md` defines shared manual verification checks.
- `configs/pipeline.json` contains executable settings and must remain
  consistent with the tracked specifications above.

## Important notice

This project is for educational and research use only. It is not a medical device and must not be used as a clinical diagnosis.
