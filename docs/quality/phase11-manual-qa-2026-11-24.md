# Phase 11 manual dashboard QA record

Recorded: 2026-11-24, Asia/Manila.
Scope: interactive checks and offline cold start in the user's existing Streamlit
environment. Overall release verification: **incomplete**; clean-environment
reproduction and remaining coverage checks are pending.

## Evidence source and environment

The user supplied dashboard details for GNB, Random Forest, SVM, and CNN and
described subsequent interactions in the project chat. The agent compared the
pasted metric values with the tracked final-evaluation completion record; it did
not observe or operate the browser session and did not rerun inference.

The repository baseline when recording was merged PR #32 at
`0118d1ea7d4d7f09ca22588d48c3c2a7a17bdab9`. The exact running process commit,
launch command, package versions, browser version, device, execution timestamps,
and screenshots were not captured. The repository baseline is not an assertion
of the browser process's exact source or environment.

## Reported observations

| Check | Result | Evidence and limit |
|---|---|---|
| All four model details panels | User-reported pass | Pasted output for each model identifies `final_refit`, `train_plus_validation`, and historical profile `final_refit_pending_test`. |
| Final-test metric display | User-reported pass; pasted values checked against saved evidence | Recall/F1 match the table below; every model shows 4,096 images and `complete; fresh-process replay verified`. |
| Evidence and score wording | User-reported pass | Pasted output separates historical development validation from final-test metrics, identifies native scores as uncalibrated, and states that bootstrap intervals were not computed. |
| Repeated same-image prediction | User-reported pass | The user explicitly confirmed matching predicted class and model score on repeated uploads. The model-by-model repetition matrix and actual class/score values were not supplied. |
| Non-cell image repeated prediction | User-reported behavior | Repeated class/score were stable. This does not establish accuracy or detection of unsuitable images. |
| Corrupted-image rejection | User-reported pass | Exact message: `The uploaded image is invalid: Image bytes could not be decoded`. |
| Recovery after invalid input | User-reported pass | A valid upload subsequently predicted successfully in the same Streamlit session without restarting. The selected model was not specified. |
| Offline cold start, all four models | User-reported pass | The user reported all four models working offline and explicitly confirmed stopping Streamlit, disconnecting, then restarting it while offline before trying them. |

The following are the pasted final-test display values and individual displayed
latencies. Latencies are session observations, not repeated benchmarks or a
model-speed ranking.

| Model | Recall | F1 | Images | Displayed latency (seconds) |
|---|---:|---:|---:|---:|
| GNB | 0.7020 | 0.7248 | 4096 | 0.0229 |
| Random Forest | 0.9141 | 0.9390 | 4096 | 0.0731 |
| SVM | 0.9985 | 0.7063 | 4096 | 0.0803 |
| CNN | 0.9156 | 0.9348 | 4096 | 0.0317 |

All four pasted panels identify configuration SHA-256
`e6943a71463f8b2fbdc6288016327ead582d948b8bddfcbecf77fc88f0e98d07`.
The three classical panels share feature fingerprint
`4f5b57fbea74ae1ef6ccacb7a57ced28f956dbb5d0bcac7f331410e9974a89a5`;
the CNN panel reports transform fingerprint
`23f0c92ddf9070faa7a8c07a66ea31733a52f6226b9c86a6ab1ea41f194590bd`.
GNB/RF show `positive_class_probability` with native class comparison; SVM shows
`decision_margin` with boundary `0.0`; CNN shows `sigmoid_probability` with
boundary `0.5`.

## Additional held-out-image access

The user explicitly reported uploading one image from the held-out test partition
and repeating its prediction after the frozen Phase 10 evaluation. This is
additional manual inference, separate from the primary 4,096-image evaluation
and its fresh-process replay. The image identifier is preserved only in the
ignored local note at
`reports/experiments/phase11_manual_qa/2026-11-24-user-reported.json`.
Partition membership was user-reported, not independently rechecked. The complete
number of model calls and selected models for that image were not supplied.

No model/configuration/threshold change was requested or made by the agent in
response to these observations. No new aggregate accuracy estimate was computed.
The immutable Phase 10 records remain unchanged; this note does not broaden their
once-only primary-evaluation claim to include subsequent interactive use.
Use training-partition or synthetic images for remaining QA.

## Offline cold-start follow-up

After initially deferring disconnection during a meeting, the user subsequently
reported that all four models worked offline. When asked to distinguish a fresh
load from an existing cached process, the user confirmed: "Yes, I stopped and
restarted it while offline."

| Model | Offline loading and prediction |
|---|---|
| GNB | User-reported pass |
| Random Forest | User-reported pass |
| SVM | User-reported pass |
| CNN | User-reported pass |

This establishes reported offline operation after a Streamlit restart in the
existing environment. It does not establish recreation of that environment from
pinned dependencies. Offline-session input identities, command/output logs,
timestamps, and a separate check for attempted downloads were not supplied; the
agent did not independently observe network state or run these checks. The
earlier pasted metrics and latencies above are not new offline measurements.

## Remaining checks

- Clean-environment reproduction: pending.
- Empty, unsupported-extension, and oversized uploads: not manually reported.
- Artifact/configuration/evidence corruption and cache-hit rejection: not manually
  reported; existing automated coverage is separate evidence.
- Complete per-model interaction coverage, runtime environment capture, and
  independent browser observation: not established by these reports.

Existing automated baseline: 2,077 tests passed with two known SVC warnings,
plus passing Ruff and whitespace checks. That suite was not rerun for this
documentation-only record.

References: [manual checklist](manual-qa.md#dashboard),
[saved final evaluation](../../reports/experiments/phase10_final_evaluation_completion.json).
