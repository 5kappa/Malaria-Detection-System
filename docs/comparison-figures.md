# Final-comparison figures

These figures visualize the saved aggregate final-test results for the four
frozen baseline pipelines. Generating them does not deserialize models, open
images or per-image prediction records, fit anything, or rerun inference.
The source is the checksum-pinned
[Phase 10 completion record](../reports/experiments/phase10_final_evaluation_completion.json).

## Regeneration

From the project root in PowerShell, with the documented dependencies installed:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m malaria_detection.reporting.comparison_figures
```

The plotting command refuses a completion file that differs from its reviewed
SHA-256 pin and requires completed evaluation and verified replay. It writes to
the generated, Git-ignored `reports/figures/phase11_final_comparison/` directory.
Rerunning regenerates these derived files; it does not overwrite source evidence.

| Local output | Purpose |
|---|---|
| `recall_specificity.png` / `.svg` | Parasitized recall and Uninfected specificity on a shared percentage axis. |
| `error_counts.png` / `.svg` | False negatives and false positives on a shared count axis. |
| `plotted_values.csv` | Full-precision saved values used for both charts, with fixed model ordering and image count. |
| `provenance.json` | Source path/checksum, plotting-source checksum, Python/Matplotlib versions, font, dimensions/DPI, and output checksums. |

PNG exports are 1,890 by 1,116 pixels; SVG exports are scalable for capstone
documents. The generator source and these instructions are tracked; the derived
exports remain local for the release archive. Preserve the CSV and provenance
alongside any copied figures. The provenance creation timestamp describes figure
generation, not the original test evaluation.

## Interpretation and presentation

Both plots use the same GNB, Random Forest, SVM, CNN order and start their y-axis
at zero. Recall and specificity have different denominators: 2,037 parasitized
and 2,059 uninfected test cells. All four models used the same 4,096 images from
29 canonical patients. Displayed percentages have two decimals; the CSV retains
the saved full-precision ratios. No metrics are re-estimated from predictions.

The SVM has the fewest false negatives (3), while Random Forest has the fewest
false positives (67). The SVM's high recall accompanies 1,689 false positives;
the plots describe that trade-off, not a test-driven replacement of the original
training-selected model or a reason to retune its threshold.

Cells within a patient are dependent. These original charts contain no bootstrap
intervals. A separate [derived report](../reports/experiments/phase10_patient_bootstrap_2026-12-04.md)
provides descriptive patient-cluster intervals as of 2026-12-04; the historical
chart exports and their provenance remain unchanged. The charts make no statistical-significance or clinical-diagnostic
claim. These are descriptive frozen-pipeline comparisons. Native score magnitudes
are not plotted or compared across families. Validation results and dashboard
sample latencies are not substituted for final-test evidence.

## Verification

The plotting tests generate exports using a temporary root containing only the
aggregate completion file, check CSV agreement with saved metrics/counts,
verify provenance hashes and PNG/SVG readability, and reject changed evidence
before creating outputs. They need no dataset or model files.

The initial local PNG exports were visually inspected: titles, legends, value
labels, and captions fit without overlap or clipping. SVG XML was parsed by the
test. Both chart SVGs were subsequently rendered and visually inspected in local
Chrome 157.0.8103.79 without clipping; screenshots are in the ignored methodology
preview directory. Check appearance again when embedding in a particular final
document.
The full suite after adding this module passed 2,079 tests with two known SVC
warnings in the original development environment; Ruff and whitespace checks
passed. This is separate from user-reported offline operation in the fresh
environment, where the full suite was not run.
The [model cards](model-cards.md) provide the complete metric/confusion tables;
the [methodology](methodology.md) explains selection, final evaluation, and replay.
