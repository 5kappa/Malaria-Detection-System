from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from malaria_detection.classical_search import SearchCandidate
from malaria_detection.classical_selection_benchmark import (
    benchmark_classical_candidates,
)
from malaria_detection.config import load_config
from malaria_detection.feature_cache import FeatureCache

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
