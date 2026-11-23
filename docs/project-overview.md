# Project Overview

## Purpose

The Malaria Detection System is a local, learning-first university capstone
that classifies one segmented blood-cell image as `Parasitized` or
`Uninfected`. It compares reproducible classical machine-learning pipelines
with a transfer-learned convolutional neural network.

This is an educational research prototype. It is not a medical device and must
not be presented as a diagnosis, treatment recommendation, or substitute for
microscopy, laboratory confirmation, or clinical judgment.

## Approved model families

The main comparison contains exactly four model families:

1. Gaussian Naive Bayes (GNB)
2. Random Forest (RF)
3. Support Vector Machine (SVM)
4. Convolutional Neural Network (CNN)

LinearSVC and RBF-SVC are candidate configurations within the single SVM
family. ImageNet-pretrained EfficientNetB0 is the preselected backbone for the
single CNN family; ResNet50 was evaluated only for hardware feasibility. The
project does not claim to identify the best CNN architecture, and these choices
do not expand the four-model allowlist.

## Data and leakage boundary

The expected local NIH cell-image dataset contains 27,558 images, balanced
between `Parasitized` and `Uninfected`. Raw data remains local and outside Git.

Canonical-patient and exact SHA-256 duplicate relationships are merged into a
connected `leakage_group_id`. The fixed 70/15/15 partitions and classical
cross-validation folds must keep every leakage component intact. Patient
identity controls grouping only and is never a model input feature.

## Model paths

- The three classical models consume the same locked 1,838-value HOG/LBP/HSV
  baseline extracted from aspect-preserving, black-padded 64 by 64 RGB images.
  GNB and SVM use fold-local scaling; Random Forest remains unscaled; PCA is not
  part of the baseline.
- The CNN consumes a separate 128 by 128 aspect-preserving, black-padded RGB
  tensor using the normalization associated with its selected official
  Torchvision pretrained weights.

Training, evaluation, and dashboard inference must reuse the same deterministic
model-family preprocessing. Training-only CNN augmentation must never affect
validation, test, or uploaded inference images.

## Evaluation and delivery

Parasitized recall is the primary selection metric and F1 is secondary. The
held-out test partition stayed sealed until every final model, feature, and
decision contract was frozen. Phase 10's one-time comparison and separate
fresh-process replay are complete. Final test evidence is descriptive and must
not drive a new model, feature, or threshold choice. Optional patient-cluster
bootstrap analysis is deferred; the saved predictions remain the only input
for any future uncertainty analysis.

Classical models use trusted local `pipeline.joblib` artifacts. The CNN uses a
trusted weights-only `weights.pt` state dictionary and an allowlisted offline
reconstruction path. The Streamlit dashboard evaluates only the selected model
and displays its predicted class and native, explicitly uncalibrated model
score. It does not vote or present an ensemble diagnosis.

## Authority map

- `prd.md`: product requirements and acceptance criteria.
- `architecture.md`: component boundaries and end-to-end technical design.
- `docs/specifications/modeling-direction.md`: adviser-approved experimental
  decisions and selection protocols.
- `docs/specifications/post-consultation-roadmap.md`: the single shared phase
  roadmap and completion gates.
- `tasks.md`: short checklist for the active phase only.
- `docs/project-handoff.md`: current verified state and immediate action.
- `configs/pipeline.json`: executable settings already represented in code;
  it must remain consistent with the tracked specifications.

