from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import malaria_detection.classical.classical_selection_benchmark as benchmark_module
from malaria_detection.classical.classical_search import (
    SearchCandidate,
    _write_json_atomic,
)
from malaria_detection.classical.classical_selection_benchmark import (
    _authenticate_benchmark_identities,
    benchmark_classical_candidates,
    run_configured_gnb_selection_benchmark,
)
from malaria_detection.classical.feature_cache import FeatureCache
from malaria_detection.config import load_config
from malaria_detection.dataset.manifest import fingerprint_split_assignments

REVIEWED_BENCHMARK_PATH = Path(
    "reports/experiments/phase5_gnb_selection_benchmark.json"
)
REVIEWED_BENCHMARK_CHECKSUM_PATH = Path(
    "reports/experiments/phase5_gnb_selection_benchmark.sha256"
)


def test_benchmark_classical_candidates_uses_training_rows_only() -> None:
    config = copy.deepcopy(load_config("configs/pipeline.json"))
    config["training"]["selection_benchmark"].update(
        {
            "sample_count": 8,
            "warmup_rounds": 1,
            "measured_rounds": 2,
        }
    )
    manifest_ids = tuple(f"train-{index}.png" for index in range(20)) + (
        "validation.png",
        "test.png",
    )
    labels = np.asarray([index % 2 for index in range(20)] + [1, 0], dtype=np.int64)
    features = np.asarray(
        [
            [float(index), float(label), float(index * 2 + label)]
            for index, label in enumerate(labels)
        ],
        dtype=np.float64,
    )
    feature_cache = FeatureCache(
        features=features,
        labels=labels,
        manifest_ids=manifest_ids,
        metadata={},
    )
    manifest_rows = [
        {
            "relative_path": record_id,
            "partition": "train" if index < 20 else record_id.removesuffix(".png"),
        }
        for index, record_id in enumerate(manifest_ids)
    ]
    candidates = [
        SearchCandidate(
            candidate_id=f"gnb-{index}",
            model_key="gaussian_naive_bayes",
            svm_branch=None,
            parameters={"var_smoothing": smoothing},
        )
        for index, smoothing in enumerate((1e-9, 1e-8), start=1)
    ]

    result = benchmark_classical_candidates(
        feature_cache,
        manifest_rows,
        candidates,
        config,
    )

    assert result["training_record_count"] == 20
    assert result["sample_record_count"] == 8
    assert result["sample_partition_counts"] == {
        "train": 8,
        "validation": 0,
        "test": 0,
    }
    assert len(result["candidate_results"]) == 2
    assert all(
        candidate["mean_inference_latency_seconds"] > 0
        and candidate["serialized_artifact_bytes"] > 0
        for candidate in result["candidate_results"]
    )


def test_benchmark_authentication_rejects_changed_partition_assignment() -> None:
    manifest_rows = [
        {"relative_path": "a.png", "partition": "train"},
        {"relative_path": "b.png", "partition": "validation"},
    ]
    original_split_fingerprint = fingerprint_split_assignments(
        {Path("a.png"): "train", Path("b.png"): "test"}
    )
    feature_cache = FeatureCache(
        features=np.zeros((2, 1), dtype=np.float64),
        labels=np.asarray([0, 1], dtype=np.int64),
        manifest_ids=("a.png", "b.png"),
        metadata={
            "feature_fingerprint": "3" * 64,
            "cache_key": "4" * 64,
            "content_fingerprint": "5" * 64,
        },
    )
    search_results = {
        "manifest_fingerprint": "1" * 64,
        "split_fingerprint": original_split_fingerprint,
        "feature_fingerprint": "3" * 64,
        "feature_cache_key": "4" * 64,
        "feature_content_fingerprint": "5" * 64,
    }

    with pytest.raises(ValueError, match="split fingerprint"):
        _authenticate_benchmark_identities(
            manifest_rows,
            {
                "manifest_fingerprint": "1" * 64,
                "split_fingerprint": original_split_fingerprint,
            },
            feature_cache,
            search_results,
        )


@pytest.mark.parametrize(
    ("evidence_key", "message"),
    [
        ("manifest_fingerprint", "manifest fingerprint"),
        ("split_fingerprint", "split fingerprint"),
        ("feature_fingerprint", "feature fingerprint"),
        ("feature_cache_key", "feature-cache key"),
        ("feature_content_fingerprint", "feature-cache content fingerprint"),
    ],
)
def test_benchmark_authentication_binds_search_evidence_identities(
    evidence_key: str,
    message: str,
) -> None:
    manifest_rows = [{"relative_path": "a.png", "partition": "train"}]
    split_fingerprint = fingerprint_split_assignments({Path("a.png"): "train"})
    feature_cache = FeatureCache(
        features=np.zeros((1, 1), dtype=np.float64),
        labels=np.asarray([0], dtype=np.int64),
        manifest_ids=("a.png",),
        metadata={
            "feature_fingerprint": "3" * 64,
            "cache_key": "4" * 64,
            "content_fingerprint": "5" * 64,
        },
    )
    search_results = {
        "manifest_fingerprint": "1" * 64,
        "split_fingerprint": split_fingerprint,
        "feature_fingerprint": "3" * 64,
        "feature_cache_key": "4" * 64,
        "feature_content_fingerprint": "5" * 64,
    }
    search_results[evidence_key] = "9" * 64

    with pytest.raises(ValueError, match=message):
        _authenticate_benchmark_identities(
            manifest_rows,
            {
                "manifest_fingerprint": "1" * 64,
                "split_fingerprint": split_fingerprint,
            },
            feature_cache,
            search_results,
        )


def test_configured_benchmark_rejects_existing_output_before_loading_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_path = tmp_path / "benchmark.json"
    output_path.write_text("frozen evidence\n", encoding="utf-8")
    monkeypatch.setattr(
        benchmark_module,
        "load_config",
        lambda _path: pytest.fail("inputs were loaded before output preflight"),
    )

    with pytest.raises(FileExistsError, match="already exists"):
        run_configured_gnb_selection_benchmark(
            tmp_path,
            tmp_path / "config.json",
            tmp_path / "search.json",
            tmp_path / "search.sha256",
            output_path,
        )

    assert output_path.read_text(encoding="utf-8") == "frozen evidence\n"


def test_exclusive_json_write_refuses_to_replace_existing_file(tmp_path: Path) -> None:
    output_path = tmp_path / "evidence.json"
    output_path.write_text("frozen evidence\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        _write_json_atomic(
            output_path,
            {"status": "new"},
            replace_existing=False,
        )

    assert output_path.read_text(encoding="utf-8") == "frozen evidence\n"


def test_exclusive_json_write_publishes_new_file(tmp_path: Path) -> None:
    output_path = tmp_path / "evidence.json"

    _write_json_atomic(
        output_path,
        {"status": "new"},
        replace_existing=False,
    )

    assert json.loads(output_path.read_text(encoding="utf-8")) == {"status": "new"}


def test_reviewed_gnb_benchmark_is_authenticated_and_training_only() -> None:
    benchmark = json.loads(REVIEWED_BENCHMARK_PATH.read_text(encoding="utf-8"))
    expected_checksum = REVIEWED_BENCHMARK_CHECKSUM_PATH.read_text(
        encoding="utf-8"
    ).split()[0]

    assert hashlib.sha256(REVIEWED_BENCHMARK_PATH.read_bytes()).hexdigest() == (
        expected_checksum
    )
    assert benchmark["training_record_count"] == 19305
    assert benchmark["sample_record_count"] == 128
    assert benchmark["sample_partition_counts"] == {
        "train": 128,
        "validation": 0,
        "test": 0,
    }
    assert benchmark["validation_rows_used"] == 0
    assert benchmark["test_rows_used"] == 0
    assert benchmark["selected_candidate"]["candidate_id"] == (
        "gaussian_naive_bayes-06"
    )
