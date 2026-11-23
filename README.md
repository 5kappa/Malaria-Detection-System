# Malaria Detection System

A local Streamlit capstone application for classifying segmented blood-cell images as Parasitized or Uninfected. The adviser-approved comparison covers three classical models using handcrafted features and one transfer-learned CNN.

## Project status

Roadmap Phases 1 through 8 are complete. The authenticated development-demo
artifacts and one-model-at-a-time dashboard cover GNB, Random Forest, SVM, and
CNN. The Phase 8 scope gate declined optional feature ablation because the
remaining schedule cannot support it, so Phase 9 is skipped and Phase 10 final
evaluation is active. The frozen GNB, Random Forest, SVM, and EfficientNetB0
pipelines have been refitted on the combined training and validation rows. The
fixed held-out test partition remains sealed; no final-test metric has been
produced or used to revise a pipeline.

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
python -m malaria_detection.environment_report --output "reports/environment.$workstationName.json"
```

The `--output` argument is required, and its parent directory must already exist. Workstation-qualified reports are ignored by Git through `reports/environment.*.json`; the tracked `reports/environment.json` reference report is not overwritten.

## Dataset manifest

Obtain the two official NLM patient-to-cell mapping CSVs separately and keep
the raw dataset immutable. Then generate the ignored local manifest and audit
sidecar from the repository root:

```powershell
$env:PYTHONPATH = "$PWD\src"
$mappingRoot = "C:\path\to\official-nlm-mappings"
python -m malaria_detection.manifest `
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
partition as sealed. Use `--config` to select a different configuration path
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
python -m malaria_detection.feature_extraction `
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
.\.venv\Scripts\python.exe -m malaria_detection.cnn_stability_runner `
  --preflight-only
```

After the preflight reports `"status": "ready"`, start the full run:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.cnn_stability_runner
```

The runner writes progress after every epoch and atomically updates
`reports/experiments/phase6_cnn_stability.json`. A completed seed receives its
own weights-only checkpoint in the same directory. Inspect progress from a
second PowerShell window with:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.cnn_stability_runner --status
```

Request a safe pause with:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.cnn_stability_runner --pause
```

The training process finishes its current epoch, saves the model, optimizer,
early-stopping history, best checkpoint, shuffle state, augmentation state, and
Torch random state, then exits with status `paused`. Resume with:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.cnn_stability_runner --resume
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
.\.venv\Scripts\python.exe -m malaria_detection.final_refit_runner `
  --preflight-only
```

Start a new final refit only when the preflight reports `"status": "ready"`:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.final_refit_runner --run
```

Resume an interrupted run, or authenticate an already completed run, with:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.final_refit_runner --resume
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
`models/final/` until the one-time held-out evaluation is complete.

Launch the dashboard with:

```powershell
streamlit run app/streamlit_app.py
```

## Documentation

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
