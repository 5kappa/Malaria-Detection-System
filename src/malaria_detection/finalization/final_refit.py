"""Test-sealed row planning for the final train-plus-validation refit."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from malaria_detection.classical.classical_search import SearchCandidate
from malaria_detection.classical.feature_cache import FeatureCache
from malaria_detection.classical.registry import build_classical_pipeline

ManifestRow = Mapping[str, object]
Config = Mapping[str, Any]

FINAL_REFIT_PARTITIONS = frozenset({"train", "validation"})
ALLOWED_MANIFEST_PARTITIONS = FINAL_REFIT_PARTITIONS | {"test", "excluded"}


@dataclass(frozen=True)
class FinalRefitPlan:
    """Ordered fit rows plus metadata-only partition evidence."""

    fit_rows: tuple[ManifestRow, ...]
    training_record_count: int
    validation_record_count: int
    test_record_count: int
    excluded_record_count: int
    fit_ids_sha256: str


@dataclass(frozen=True)
class ClassicalFinalRefitData:
    """Aligned classical feature rows for a sealed final refit."""

    features: np.ndarray
    labels: np.ndarray
    manifest_ids: tuple[str, ...]
    fit_ids_sha256: str


@dataclass(frozen=True)
class ClassicalFinalRefitResult:
    """One freshly fitted frozen classical pipeline and its fit provenance."""

    model_key: str
    candidate_id: str
    pipeline: object
    fit_record_count: int
    fit_ids_sha256: str
    fit_duration_seconds: float


def _manifest_id(row: ManifestRow) -> str:
    manifest_id = row.get("relative_path")
    if not isinstance(manifest_id, str):
        raise TypeError("Final refit row relative_path must be a string")
    if not manifest_id:
        raise ValueError("Final refit rows require a non-empty relative_path")
    return manifest_id


def _partition(row: ManifestRow) -> str:
    partition = row.get("partition")
    if not isinstance(partition, str):
        raise TypeError("Final refit row partition must be a string")
    return partition


def validate_final_refit_fit_rows(rows: Sequence[ManifestRow]) -> None:
    """Reject any fit collection containing non-development rows."""
    if not rows:
        raise ValueError("Final refit requires train-plus-validation rows")

    manifest_ids: set[str] = set()
    observed_partitions: set[str] = set()
    for row in rows:
        manifest_id = _manifest_id(row)
        if manifest_id in manifest_ids:
            raise ValueError(f"Final refit rows contain duplicate ID: {manifest_id}")
        manifest_ids.add(manifest_id)

        partition = _partition(row)
        if partition not in FINAL_REFIT_PARTITIONS:
            raise ValueError(
                "Final refit fit rows may contain only train and validation rows; "
                f"received {partition!r}"
            )
        observed_partitions.add(partition)

    if observed_partitions != FINAL_REFIT_PARTITIONS:
        raise ValueError("Final refit requires both train and validation rows")


def build_final_refit_plan(manifest_rows: Sequence[ManifestRow]) -> FinalRefitPlan:
    """Select ordered development rows without opening images or feature arrays."""
    if not manifest_rows:
        raise ValueError("Final refit planning requires manifest rows")

    partition_counts = {
        partition: 0 for partition in sorted(ALLOWED_MANIFEST_PARTITIONS)
    }
    manifest_ids: set[str] = set()
    fit_rows: list[ManifestRow] = []
    for row in manifest_rows:
        manifest_id = _manifest_id(row)
        if manifest_id in manifest_ids:
            raise ValueError(f"Manifest contains duplicate ID: {manifest_id}")
        manifest_ids.add(manifest_id)

        partition = _partition(row)
        if partition not in ALLOWED_MANIFEST_PARTITIONS:
            raise ValueError(f"Manifest contains unknown partition: {partition!r}")
        partition_counts[partition] += 1
        if partition in FINAL_REFIT_PARTITIONS:
            fit_rows.append(row)

    for required_partition in ("train", "validation", "test"):
        if partition_counts[required_partition] == 0:
            raise ValueError(
                f"Final refit planning requires {required_partition} rows"
            )

    validate_final_refit_fit_rows(fit_rows)
    fit_ids = sorted(_manifest_id(row) for row in fit_rows)
    fit_ids_sha256 = hashlib.sha256(
        "\n".join(fit_ids).encode("utf-8")
    ).hexdigest()
    return FinalRefitPlan(
        fit_rows=tuple(fit_rows),
        training_record_count=partition_counts["train"],
        validation_record_count=partition_counts["validation"],
        test_record_count=partition_counts["test"],
        excluded_record_count=partition_counts["excluded"],
        fit_ids_sha256=fit_ids_sha256,
    )


def select_classical_final_refit_data(
    plan: FinalRefitPlan,
    feature_cache: FeatureCache,
) -> ClassicalFinalRefitData:
    """Align cached features to the ordered, test-free final-refit rows."""
    validate_final_refit_fit_rows(plan.fit_rows)
    cache_ids = feature_cache.manifest_ids
    if len(set(cache_ids)) != len(cache_ids):
        raise ValueError("Feature cache contains duplicate manifest IDs")
    if feature_cache.features.ndim != 2:
        raise ValueError("Feature cache must contain a two-dimensional matrix")
    if feature_cache.labels.ndim != 1:
        raise ValueError("Feature cache labels must be one-dimensional")
    if not (
        feature_cache.features.shape[0]
        == feature_cache.labels.shape[0]
        == len(cache_ids)
    ):
        raise ValueError("Feature cache rows, labels, and IDs must align")

    positions = {manifest_id: index for index, manifest_id in enumerate(cache_ids)}
    fit_ids = tuple(_manifest_id(row) for row in plan.fit_rows)
    missing_ids = [manifest_id for manifest_id in fit_ids if manifest_id not in positions]
    if missing_ids:
        raise ValueError(
            "Feature cache is missing final-refit manifest IDs: "
            + ", ".join(missing_ids)
        )

    indices = np.asarray([positions[manifest_id] for manifest_id in fit_ids])
    features = np.ascontiguousarray(feature_cache.features[indices])
    labels = np.ascontiguousarray(feature_cache.labels[indices])
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Classical final refit requires both binary classes")
    return ClassicalFinalRefitData(
        features=features,
        labels=labels,
        manifest_ids=fit_ids,
        fit_ids_sha256=plan.fit_ids_sha256,
    )


def fit_frozen_classical_candidates(
    data: ClassicalFinalRefitData,
    candidates: Sequence[SearchCandidate],
    config: Config,
) -> tuple[ClassicalFinalRefitResult, ...]:
    """Fit fresh frozen-candidate pipelines on train plus validation only."""
    final_refit = config["training"]["final_refit"]
    expected_candidates = final_refit["classical_candidates"]
    expected_order = tuple(expected_candidates)
    actual_order = tuple(candidate.model_key for candidate in candidates)
    if actual_order != expected_order:
        raise ValueError("Final classical candidates are not in the required order")
    for candidate in candidates:
        expected_id = expected_candidates[candidate.model_key]
        if candidate.candidate_id != expected_id:
            raise ValueError(
                f"Final classical candidate for {candidate.model_key!r} must be "
                f"{expected_id!r}"
            )

    if data.features.ndim != 2 or data.labels.ndim != 1:
        raise ValueError("Classical final-refit arrays have invalid dimensions")
    if not (
        data.features.shape[0] == data.labels.shape[0] == len(data.manifest_ids)
    ):
        raise ValueError("Classical final-refit arrays and IDs must align")
    if set(np.unique(data.labels)) != {0, 1}:
        raise ValueError("Classical final refit requires both binary classes")

    results: list[ClassicalFinalRefitResult] = []
    for candidate in candidates:
        pipeline = build_classical_pipeline(
            candidate.model_key,
            config,
            svm_branch=candidate.svm_branch,
        )
        pipeline.set_params(**candidate.pipeline_parameters)
        started = time.perf_counter()
        pipeline.fit(data.features, data.labels)
        fit_duration = time.perf_counter() - started
        results.append(
            ClassicalFinalRefitResult(
                model_key=candidate.model_key,
                candidate_id=candidate.candidate_id,
                pipeline=pipeline,
                fit_record_count=len(data.manifest_ids),
                fit_ids_sha256=data.fit_ids_sha256,
                fit_duration_seconds=fit_duration,
            )
        )
    return tuple(results)
