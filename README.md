# Malaria Detection System

A local Streamlit capstone application for classifying segmented blood-cell images as Parasitized or Uninfected using handcrafted image features and five classical machine-learning classifiers.

## Project status

The foundational requirements, product specification, architecture, task plan, and directory structure are in place. Training and dashboard implementation are the next phases.

## Dataset

The expected dataset location is:

```text
data/raw/cell_images/Parasitized/
data/raw/cell_images/Uninfected/
```

The current local dataset contains 27,558 images: 13,779 in each class. Raw data is intentionally excluded from Git.

## Approved classifiers

- Logistic Regression
- Decision Tree Classifier
- k-Nearest Neighbors
- Gaussian Naive Bayes
- Random Forest

## Planned feature pipeline

Images will be normalized to RGB and resized to 64 by 64. The initial feature vector combines grayscale HOG, a uniform-LBP histogram, and HSV color histograms. Parasitized recall is the primary model-comparison metric, with F1 as the secondary metric.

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

The future dashboard launch command will be:

```powershell
streamlit run app/streamlit_app.py
```

## Documentation

- `prd.md` defines product scope, user stories, requirements, and acceptance criteria.
- `architecture.md` defines the data, training, artifact, inference, and UI design.
- `tasks.md` is the implementation checklist and recommended execution order.
- `configs/pipeline.json` is the single source of truth for data, preprocessing, features, model searches, evaluation, artifacts, and dashboard limits.

## Important notice

This project is for educational and research use only. It is not a medical device and must not be used as a clinical diagnosis.
