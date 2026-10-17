# Malaria Detection System

A local Streamlit capstone application for classifying segmented blood-cell images as Parasitized or Uninfected. The adviser-approved comparison covers three classical models using handcrafted features and one transfer-learned CNN.

## Project status

The post-consultation Phase 1 contract migration is in progress. Model identity, leakage-safe outer splits, five-fold leakage-component-grouped classical cross-validation, separate classical and CNN preprocessing, the classical baseline feature/scaling/search procedures, native-score semantics, and their configuration tests have been migrated. The next slice encodes trusted artifact types, compatibility fingerprints, and the one-model dashboard selector. Do not resume Phase 2 manifest generation until the Phase 1 migration gate is complete.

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

The three classical models share a locked 1,838-value baseline: HOG (1,764), a foreground-only uniform-LBP histogram (26), and foreground-only HSV histograms (48), extracted from 64 by 64 RGB images. The CNN uses a separate 128 by 128 aspect-preserving, black-padded tensor path. EfficientNetB0 and ResNet50 are candidate backbones within the single CNN family; one will be selected under the recorded hardware and validation protocol.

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

The future dashboard launch command will be:

```powershell
streamlit run app/streamlit_app.py
```

## Documentation

- `docs/project-overview.md` gives the concise, stable project identity and authority map.
- `docs/project-handoff.md` records the current state and immediate next slice.
- `prd.md` defines product scope, user stories, requirements, and acceptance criteria.
- `architecture.md` defines the data, training, artifact, inference, and UI design.
- `tasks.md` is the granular implementation checklist.
- `docs/specifications/modeling-direction.md` is the authority for the adviser-approved model lineup and experimental protocol.
- `docs/specifications/post-consultation-roadmap.md` is the single shared phase roadmap and records completion gates.
- `docs/specifications/post-consultation-conflicts.md` records legacy assumptions that must not be reintroduced.
- `docs/quality/manual-qa.md` defines shared manual verification checks.
- `configs/pipeline.json` contains executable settings already represented in code; during migration it must be interpreted consistently with the tracked specifications above.

## Important notice

This project is for educational and research use only. It is not a medical device and must not be used as a clinical diagnosis.
