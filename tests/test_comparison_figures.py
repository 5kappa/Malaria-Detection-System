import csv
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

import pytest
from PIL import Image

from malaria_detection.reporting.comparison_figures import (
    COMPLETION_RELATIVE,
    COMPLETION_SHA256,
    OUTPUT_RELATIVE,
    generate_comparison_figures,
)


def test_generate_figures_uses_only_reviewed_aggregate_evidence(tmp_path: Path) -> None:
    # No raw data, model files, or per-image prediction records exist in this fixture.
    source = tmp_path / COMPLETION_RELATIVE
    source.parent.mkdir(parents=True)
    source.write_bytes(COMPLETION_RELATIVE.read_bytes())
    report = json.loads(source.read_bytes())

    output = generate_comparison_figures(tmp_path)

    with (output / "plotted_values.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["model_key"] for row in rows] == [
        "gaussian_naive_bayes", "random_forest", "svm", "cnn",
    ]
    for row in rows:
        expected = report["models"][row["model_key"]]
        assert float(row["recall"]) == expected["metrics"]["recall"]
        assert float(row["specificity"]) == expected["metrics"]["specificity"]
        assert int(row["false_negative"]) == expected["confusion_matrix"]["false_negative"]
        assert int(row["false_positive"]) == expected["confusion_matrix"]["false_positive"]
        assert int(row["record_count"]) == 4096
    provenance = json.loads((output / "provenance.json").read_bytes())
    assert provenance["source_sha256"] == COMPLETION_SHA256
    assert provenance["inference_run"] is False
    assert provenance["metrics_recomputed"] is False
    for name, expected_hash in provenance["outputs"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected_hash
    for stem in ("recall_specificity", "error_counts"):
        with Image.open(output / f"{stem}.png") as image:
            image.load()
            assert image.width > image.height > 800
            assert image.convert("L").getextrema() == (0, 255)
        assert ElementTree.parse(output / f"{stem}.svg").getroot().tag.endswith("svg")


def test_changed_evidence_is_rejected_before_creating_outputs(tmp_path: Path) -> None:
    source = tmp_path / COMPLETION_RELATIVE
    source.parent.mkdir(parents=True)
    source.write_bytes(COMPLETION_RELATIVE.read_bytes() + b" ")

    with pytest.raises(ValueError, match="reviewed completion checksum"):
        generate_comparison_figures(tmp_path)

    assert not (tmp_path / OUTPUT_RELATIVE).exists()
