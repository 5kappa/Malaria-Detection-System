# Methodology and evidence flow

Prepared: 2026-11-24. This educational study compares four frozen pipelines for
classifying segmented cell images, not clinical diagnoses. These Mermaid diagrams
summarize the completed protocol and current dashboard. They are documentation,
not instructions to repeat final evaluation, replay, or fitting.

## Study development and final evaluation

Arrows show data/evidence dependencies. Incoming data arrows do not bypass the
freeze, preflight, or explicit authorization gates described below.

```mermaid
flowchart TD
    A["Local images and official patient mappings"] --> B["Audit identity, decoding, and duplicate groups"]
    B --> C["Fixed patient-plus-duplicate grouped split"]
    C --> TR["Training: 19,305 images"]
    C --> VA["Validation: 4,157 images"]
    C --> TE["Held-out test: 4,096 images"]

    TR --> CV["Classical searches: five grouped training folds"]
    CV --> CL["Frozen GNB, Random Forest, and SVM candidates"]
    CL --> VD["Classical validation diagnostics; no reselection"]
    VA --> VD
    TR --> CS["Preselected EfficientNetB0 stability: seeds 42, 43, 44"]
    VA --> CS
    CS --> CN["Frozen CNN: seed 42, Stage 1 = 7 epochs, Stage 2 = 20 epochs"]

    CL --> F["Freeze features, preprocessing, models, and decision rules"]
    VD --> F
    CN --> F
    F --> R["Final refit: 23,462 train-plus-validation rows"]
    TR -.-> R
    VA -.-> R
    R --> ART["Four authenticated final artifact pairs"]
    ART --> PF["Label-blind final-evaluation preflight"]
    PF --> AUTH["Explicit checksum-bound opening authorization"]
    AUTH --> EVAL["One primary final evaluation per frozen pipeline"]
    TE --> EVAL
    EVAL --> SAVE["Immutable predictions, scores, metrics, and provenance"]
    SAVE --> REP["Separate fresh-process replay of saved predictions"]
    ART -.-> REP
    TE -.-> REP
    REP --> DONE["Verified replay and aggregate completion record"]
```

The dataset has 200 canonical patients. Patient and exact-byte duplicate
relationships form connected leakage groups; whole groups remain in one holdout
partition and one classical training-CV fold. There are 140/31/29 patients in
train/validation/test. The local audit reports no exact-byte duplicates.

The three classical families share the locked 1,838-value HOG/LBP/HSV
representation from 64 by 64 padded RGB images. GNB/SVM scaling is fitted inside
each training fold; Random Forest remains unscaled. CNN development uses its
separate 128 by 128 tensor transform. Training augmentation is restricted to
fitting rows. Image preprocessing and feature computation do not authorize
fitting learned transformations on validation or test rows during development.

Training-CV recall-first rules selected the classical candidates and advanced
the RBF SVM reference. Subsequent classical validation reported its positive
bias without changing that selection. The CNN backbone was preselected;
ResNet50 was retained only in hardware-feasibility evidence. Stability runs used
development validation for the predeclared stopping protocol; final CNN epoch
counts were frozen from their median best epochs. Final fitting used seed 42
and a fixed 7/20-epoch schedule without early stopping.

The optional feature-ablation phase was skipped before final evaluation. The
freeze covers representation, preprocessing, selected parameters, CNN schedule,
and native decision rules. Only after freezing did all four pipelines refit on
the combined training and validation rows. No test row was fitted. Explicit
opening authorization followed authentication of the final artifact set.

The separate replay used the same frozen artifacts and test samples to reproduce
saved decisions and native scores within absolute tolerance `1e-6`. It was not
another candidate comparison or a statistical-uncertainty estimate. The immutable
primary summary retains `primary_complete_pending_replay`; the separate verified
replay and completion record establish completion. No arrow returns from final
test results to development or threshold selection.

The later user-reported manual upload of one held-out image is disclosed in the
[QA record](quality/phase11-manual-qa-2026-11-24.md#additional-held-out-image-access).
It is separate from the historical primary evaluation and replay; it does not
change their saved records or authorize model revisions. Further QA uses synthetic
or training-partition uploads. A separately authorized
[descriptive patient-cluster bootstrap](specifications/patient-cluster-bootstrap.md)
completed on 2026-12-04 using saved predictions only. Its
[derived intervals](../reports/experiments/phase10_patient_bootstrap_2026-12-04.md)
describe each frozen pipeline without significance tests or model reselection;
they do not replace historical evaluation/replay evidence.

## Dashboard request and cache boundary

```mermaid
flowchart TD
    U["Selected model and uploaded image"] --> V["Validate size, extension, decoding; preview RGB image"]
    V --> RUN["User clicks Run prediction"]
    V -->|invalid upload| ERR["Readable error; no fallback"]
    RUN --> CHECK["Authenticate saved final-test evidence on every request"]
    CONFIG["Current configuration"] --> CHECK
    PAIR["Selected final artifact and metadata"] --> CHECK
    COMPLETE["Checksum-pinned evaluation completion record"] --> CHECK
    CHECK -->|missing or mismatched| ERR
    CHECK -->|matches| KEY["Hash configuration, final pair, and manifest files"]
    KEY --> CACHE{"Matching model resource cached?"}
    CACHE -->|miss| LOAD["Trusted allowlisted final-model loader"]
    LOAD -->|incompatible inputs| ERR
    LOAD --> PRED["Fresh preprocessing and prediction for current image"]
    CACHE -->|hit| PRED
    PRED --> OUT["Class, uncalibrated score, latency, evidence labels, disclaimer"]
```

Startup renders configuration and the selector without loading all models.
Each request checks completed evaluation/replay, selected artifact/metadata
checksums, configuration identity, dataset identities, and record counts before
cache access. A cached resource is the loaded model object, not a prediction for
another upload. Cache hits skip the trusted loader, so evidence checks outside
that loader still run for every request.

The selected local model comes from `models/final/<model_key>/`. The saved
`final_refit_pending_test` metadata profile records publication-time state;
the separate completion record establishes current evaluation completion.
Details distinguish historical development validation from final-test recall/F1
and count. Native scores are uncalibrated. The dashboard never refits a model or
reruns the final-test evaluation/replay to serve an upload.

## Export and preview status

Both diagrams were rendered and visually inspected locally on 2026-11-24 using
Mermaid 12.3.0 and Chrome 157.0.8103.79. Readable PNG/SVG exports are local under
`reports/figures/phase11_methodology/` as `study_flow` and `dashboard_flow`.
Labels and nodes fit without clipping or overlap. Markdown-host layout can vary.

The local preview used `theme: neutral`, `layout: dagre`, Arial, and flowchart
settings `htmlLabels: false`, `useMaxWidth: false`, `curve: linear`,
`wrappingWidth: 400`, `nodeSpacing: 45`, `rankSpacing: 25`. The local
`preview-provenance.json` records source/script hashes, browser/renderer versions,
and dimensions. Page network requests were blocked during rendering.

The renderer was installed only under ignored `tmp/diagram-preview/`, not added
to dashboard requirements. Its retained `render.cjs` and package lock support
later regeneration; the Mermaid blocks above remain the tracked diagram source.

## Source authorities

- [Dataset card](dataset-card.md): local composition, grouping, fingerprints,
  provenance discrepancies, and limits.
- [Model cards](model-cards.md): frozen parameters, development versus final
  evidence, confusion counts, and limitations.
- [Roadmap](specifications/post-consultation-roadmap.md): phase gates and optional
  work decisions.
- [Final completion record](../reports/experiments/phase10_final_evaluation_completion.json):
  saved metrics and replay status.
- [Dashboard source](../app/streamlit_app.py): request ordering and cache boundary.
