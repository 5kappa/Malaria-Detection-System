"""Tests for the authenticated CNN feasibility runner."""

from pathlib import Path

import pytest

from malaria_detection.cnn.cnn_feasibility_runner import (
    select_balanced_training_rows,
    write_report,
)


def _row(relative_path: str, label: int, partition: str = "train") -> dict[str, str]:
    return {
        "relative_path": relative_path,
        "label": str(label),
        "partition": partition,
    }


def test_select_balanced_training_rows_is_deterministic_and_training_only() -> None:
    rows = [
        *[_row(f"negative-{index}.png", 0) for index in range(5)],
        *[_row(f"positive-{index}.png", 1) for index in range(5)],
        _row("validation-negative.png", 0, "validation"),
        _row("test-positive.png", 1, "test"),
    ]

    first = select_balanced_training_rows(rows, batch_size=4, seed=42)
    second = select_balanced_training_rows(rows, batch_size=4, seed=42)

    assert first == second
    assert {row["partition"] for row in first} == {"train"}
    assert [row["label"] for row in first].count("0") == 2
    assert [row["label"] for row in first].count("1") == 2


@pytest.mark.parametrize("batch_size", [0, 1, 3])
def test_select_balanced_training_rows_rejects_invalid_batch_size(
    batch_size: int,
) -> None:
    with pytest.raises(ValueError, match="positive even integer"):
        select_balanced_training_rows([], batch_size=batch_size, seed=42)


def test_write_report_refuses_to_replace_existing_evidence(tmp_path: Path) -> None:
    output_path = tmp_path / "report.json"
    write_report({"status": "first"}, output_path)

    with pytest.raises(FileExistsError):
        write_report({"status": "replacement"}, output_path)

    assert output_path.read_text(encoding="utf-8") == '{\n  "status": "first"\n}\n'
