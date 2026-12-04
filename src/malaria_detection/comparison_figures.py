"""Export descriptive charts from reviewed aggregate final-evaluation evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure

import malaria_detection

COMPLETION_RELATIVE = Path("reports/experiments/phase10_final_evaluation_completion.json")
COMPLETION_SHA256 = "913f63f98e69fbaeb18f0ec23e6a21925218494ed818ef6422c9e4c3464fc42e"
OUTPUT_RELATIVE = Path("reports/figures/phase11_final_comparison")
MODELS = (
    ("gaussian_naive_bayes", "GNB"),
    ("random_forest", "Random Forest"),
    ("svm", "SVM"),
    ("cnn", "CNN"),
)


def _save_chart(
    output: Path,
    stem: str,
    title: str,
    series: tuple[tuple[str, list[float]], tuple[str, list[float]]],
    *,
    percentage: bool,
) -> None:
    """Use a shared zero-based layout and explicit value labels for both charts."""
    figure = Figure(figsize=(10.5, 6.2), facecolor="white")
    axes = figure.subplots()
    figure.subplots_adjust(left=0.10, right=0.97, bottom=0.23, top=0.76)
    figure.text(0.10, 0.95, title, fontsize=21, weight="bold", color="#172B3A")
    figure.text(
        0.10, 0.89,
        "Same 4,096 held-out cell images | 29 patients | Positive class: Parasitized",
        fontsize=11, color="#455A64",
    )
    for offset, color, (label, values) in zip(
        (-0.19, 0.19), ("#0072B2", "#D55E00"), series, strict=True,
    ):
        plotted = [value * 100 if percentage else value for value in values]
        bars = axes.bar(
            [index + offset for index in range(len(MODELS))], plotted,
            width=0.34, label=label, color=color, zorder=3,
        )
        labels = [f"{v:.2f}%" if percentage else f"{v:,.0f}" for v in plotted]
        axes.bar_label(bars, labels=labels, padding=4, fontsize=10)
    axes.set_xticks(range(len(MODELS)), [label for _, label in MODELS], fontsize=11)
    axes.set_ylabel("Fraction of the relevant class (%)" if percentage else "Number of cells")
    axes.set_ylim(0, 110 if percentage else 1900)
    axes.set_yticks(range(0, 101, 20) if percentage else range(0, 1801, 300))
    axes.grid(axis="y", alpha=0.25, linestyle="--", zorder=0)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(loc="lower right", bbox_to_anchor=(1, 1.04), ncol=2, frameon=False)
    explanation = (
        "Recall: parasitized cells detected. Specificity: uninfected cells correctly rejected."
        if percentage else
        "False negatives: missed parasitized cells. False positives: uninfected cells labeled Parasitized."
    )
    figure.text(0.10, 0.11, explanation, fontsize=10, color="#455A64")
    figure.text(
        0.10, 0.055,
        "Frozen-model descriptive results; no confidence intervals computed. Educational research only.",
        fontsize=10, color="#455A64",
    )
    figure.savefig(output / f"{stem}.png", dpi=180)
    figure.savefig(output / f"{stem}.svg", metadata={"Date": None})


def generate_comparison_figures(project_root: Path) -> Path:
    """Read only aggregate evidence; never load models, images, or predictions."""
    payload = (project_root / COMPLETION_RELATIVE).read_bytes()
    if hashlib.sha256(payload).hexdigest() != COMPLETION_SHA256:
        raise ValueError("Comparison figures require the reviewed completion checksum")
    report = json.loads(payload)
    if report["status"] != "complete" or report["replay"]["status"] != "verified":
        raise ValueError("Comparison figures require complete evaluation and replay")
    rows = []
    for key, label in MODELS:
        record = report["models"][key]
        rows.append({
            "model_key": key, "display_name": label,
            "record_count": record["record_count"],
            "recall": record["metrics"]["recall"],
            "specificity": record["metrics"]["specificity"],
            "false_negative": record["confusion_matrix"]["false_negative"],
            "false_positive": record["confusion_matrix"]["false_positive"],
        })
    output = project_root / OUTPUT_RELATIVE
    output.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "svg.hashsalt": "phase11"}):
        _save_chart(
            output, "recall_specificity", "Recall versus specificity",
            (("Recall", [r["recall"] for r in rows]),
             ("Specificity", [r["specificity"] for r in rows])),
            percentage=True,
        )
        _save_chart(
            output, "error_counts", "False negatives versus false positives",
            (("False negatives (of 2,037 parasitized)", [r["false_negative"] for r in rows]),
             ("False positives (of 2,059 uninfected)", [r["false_positive"] for r in rows])),
            percentage=False,
        )
    with (output / "plotted_values.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    artifacts = (
        "recall_specificity.png", "recall_specificity.svg", "error_counts.png",
        "error_counts.svg", "plotted_values.csv",
    )
    provenance = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_path": COMPLETION_RELATIVE.as_posix(),
        "source_sha256": COMPLETION_SHA256,
        "plotting_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "matplotlib": matplotlib.__version__,
        "model_order": [key for key, _ in MODELS],
        "figure_size_inches": [10.5, 6.2],
        "png_dpi": 180,
        "font": "DejaVu Sans",
        "inference_run": False,
        "metrics_recomputed": False,
        "confidence_intervals_computed": False,
        "outputs": {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                    for name in artifacts},
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return output


def main() -> None:
    print(generate_comparison_figures(Path(malaria_detection.__file__).resolve().parents[2]))


if __name__ == "__main__":
    main()
