"""Benchmark tied classical candidates using training features only."""

from __future__ import annotations

import argparse
import hmac
import io
import json
import platform
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from malaria_detection.classical.classical_search import (
    SearchCandidate,
    _prediction_scores,
    _sha256_json,
    _source_code_identity,
    _write_json_atomic,
    enumerate_classical_candidates,
    load_classical_search_evidence,
    select_classical_family_candidate,
    validate_classical_search_evidence,
)
from malaria_detection.classical.feature_cache import (
    FeatureCache,
    fingerprint_feature_configuration,
    load_feature_cache,
)
from malaria_detection.classical.feature_extraction import (
    load_authenticated_manifest_rows,
)
from malaria_detection.classical.registry import build_classical_pipeline
from malaria_detection.config import load_config
from malaria_detection.dataset.manifest import fingerprint_split_assignments

Config = Mapping[str, Any]


def _require_matching_identity(
    identity_name: str,
    current_value: object,
    evidence_value: object,
) -> None:
    if (
        not isinstance(current_value, str)
        or not isinstance(evidence_value, str)
        or not hmac.compare_digest(current_value, evidence_value)
    ):
        raise ValueError(
            f"Selection benchmark {identity_name} does not match authenticated "
            "search evidence"
        )


def _authenticate_benchmark_identities(
    manifest_rows: Sequence[Mapping[str, Any]],
    manifest_metadata: Mapping[str, object],
    feature_cache: FeatureCache,
    search_results: Mapping[str, object],
) -> None:
    """Bind benchmark inputs to the split and cache used by the search."""
    included_rows = [row for row in manifest_rows if row["partition"] != "excluded"]
    split_assignments = {
        Path(str(row["relative_path"])): str(row["partition"])
        for row in included_rows
    }
    if len(split_assignments) != len(included_rows):
        raise ValueError("Selection benchmark manifest contains duplicate paths")

    recomputed_split_fingerprint = fingerprint_split_assignments(split_assignments)
    _require_matching_identity(
        "split fingerprint",
        recomputed_split_fingerprint,
        manifest_metadata.get("split_fingerprint"),
    )

    current_identities = {
        "manifest fingerprint": manifest_metadata.get("manifest_fingerprint"),
        "split fingerprint": recomputed_split_fingerprint,
        "feature fingerprint": feature_cache.metadata.get("feature_fingerprint"),
        "feature-cache key": feature_cache.metadata.get("cache_key"),
        "feature-cache content fingerprint": feature_cache.metadata.get(
            "content_fingerprint"
        ),
    }
    evidence_keys = {
        "manifest fingerprint": "manifest_fingerprint",
        "split fingerprint": "split_fingerprint",
        "feature fingerprint": "feature_fingerprint",
        "feature-cache key": "feature_cache_key",
        "feature-cache content fingerprint": "feature_content_fingerprint",
    }
    for identity_name, current_value in current_identities.items():
        _require_matching_identity(
            identity_name,
            current_value,
            search_results.get(evidence_keys[identity_name]),
        )


def _training_indices(
    feature_cache: FeatureCache,
    manifest_rows: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    cache_positions = {
        record_id: index for index, record_id in enumerate(feature_cache.manifest_ids)
    }
    training_ids = [
        str(row["relative_path"])
        for row in manifest_rows
        if row["partition"] == "train"
    ]
    if not training_ids:
        raise ValueError("Selection benchmark requires training rows")
    try:
        return np.asarray(
            [cache_positions[record_id] for record_id in training_ids],
            dtype=np.int64,
        )
    except KeyError as error:
        raise ValueError(
            "Selection benchmark training rows do not match the feature cache"
        ) from error


def _stratified_sample_indices(
    feature_cache: FeatureCache,
    training_indices: np.ndarray,
    sample_count: int,
    random_seed: int,
) -> np.ndarray:
    if sample_count > training_indices.size:
        raise ValueError("Selection benchmark sample exceeds the training partition")
    rng = np.random.default_rng(random_seed)
    training_labels = feature_cache.labels[training_indices]
    labels = np.unique(training_labels)
    base_count, remainder = divmod(sample_count, len(labels))
    selected: list[int] = []
    for label_index, label in enumerate(labels):
        label_positions = training_indices[training_labels == label]
        label_count = base_count + (label_index < remainder)
        if label_count > label_positions.size:
            raise ValueError("Selection benchmark cannot form its stratified sample")
        selected.extend(
            int(index)
            for index in rng.choice(label_positions, size=label_count, replace=False)
        )
    return np.asarray(selected, dtype=np.int64)


def benchmark_classical_candidates(
    feature_cache: FeatureCache,
    manifest_rows: Sequence[Mapping[str, Any]],
    candidates: Sequence[SearchCandidate],
    config: Config,
) -> dict[str, object]:
    """Fit and benchmark tied candidates without using holdout rows."""
    benchmark_config = config["training"]["selection_benchmark"]
    training_indices = _training_indices(feature_cache, manifest_rows)
    sample_indices = _stratified_sample_indices(
        feature_cache,
        training_indices,
        int(benchmark_config["sample_count"]),
        int(benchmark_config["random_seed"]),
    )
    training_features = feature_cache.features[training_indices]
    training_labels = feature_cache.labels[training_indices]
    fitted: list[tuple[SearchCandidate, object, float, int]] = []
    for candidate in candidates:
        pipeline = build_classical_pipeline(
            candidate.model_key,
            config,
            svm_branch=candidate.svm_branch,
        )
        pipeline.set_params(**candidate.pipeline_parameters)
        fit_started = time.perf_counter()
        pipeline.fit(training_features, training_labels)
        fit_duration = time.perf_counter() - fit_started
        artifact_buffer = io.BytesIO()
        joblib.dump(
            pipeline,
            artifact_buffer,
            compress=int(benchmark_config["serialization_compression"]),
        )
        fitted.append(
            (candidate, pipeline, fit_duration, len(artifact_buffer.getvalue()))
        )

    for _, pipeline, _, _ in fitted:
        for _ in range(int(benchmark_config["warmup_rounds"])):
            for sample_index in sample_indices:
                sample = feature_cache.features[sample_index : sample_index + 1]
                pipeline.predict(sample)  # type: ignore[attr-defined]
                _prediction_scores(pipeline, sample)

    rng = np.random.default_rng(int(benchmark_config["random_seed"]))
    elapsed_by_candidate: dict[str, list[float]] = {
        candidate.candidate_id: [] for candidate, _, _, _ in fitted
    }
    measured_rounds = int(benchmark_config["measured_rounds"])
    for _ in range(measured_rounds):
        candidate_order = rng.permutation(len(fitted))
        sample_order = rng.permutation(sample_indices)
        for candidate_index in candidate_order:
            candidate, pipeline, _, _ = fitted[int(candidate_index)]
            started = time.perf_counter()
            for sample_index in sample_order:
                sample = feature_cache.features[sample_index : sample_index + 1]
                pipeline.predict(sample)  # type: ignore[attr-defined]
                _prediction_scores(pipeline, sample)
            elapsed_by_candidate[candidate.candidate_id].append(
                (time.perf_counter() - started) / len(sample_order)
            )

    candidate_results = []
    for candidate, _, fit_duration, artifact_bytes in fitted:
        latencies = elapsed_by_candidate[candidate.candidate_id]
        candidate_results.append(
            {
                "candidate_id": candidate.candidate_id,
                "model_key": candidate.model_key,
                "parameters": candidate.parameters,
                "fit_duration_seconds": fit_duration,
                "mean_inference_latency_seconds": float(np.mean(latencies)),
                "inference_latency_std_seconds": float(np.std(latencies, ddof=0)),
                "serialized_artifact_bytes": artifact_bytes,
            }
        )

    sample_manifest_ids = [
        feature_cache.manifest_ids[int(index)] for index in sample_indices
    ]
    return {
        "benchmark_config": dict(benchmark_config),
        "training_record_count": int(training_indices.size),
        "sample_record_count": len(sample_manifest_ids),
        "sample_partition_counts": {
            "train": len(sample_manifest_ids),
            "validation": 0,
            "test": 0,
        },
        "sample_manifest_ids_fingerprint": _sha256_json(sample_manifest_ids),
        "candidate_results": candidate_results,
    }


def run_configured_gnb_selection_benchmark(
    project_root: Path,
    config_path: Path,
    search_results_path: Path,
    search_checksum_path: Path,
    output_path: Path,
) -> dict[str, object]:
    """Authenticate inputs, benchmark tied GNB candidates, and save the result."""
    if output_path.exists():
        raise FileExistsError(
            "Selection benchmark output already exists; use a separate output path"
        )
    root = project_root.resolve()
    config = load_config(config_path)
    paths = config["paths"]
    manifest_path = root / str(paths["manifest_path"])
    manifest_metadata_path = manifest_path.with_suffix(".json")
    manifest_metadata = json.loads(
        manifest_metadata_path.read_text(encoding="utf-8")
    )
    manifest_rows = load_authenticated_manifest_rows(
        manifest_path,
        str(manifest_metadata["manifest_fingerprint"]),
    )
    feature_fingerprint = fingerprint_feature_configuration(
        config["image_preprocessing"]["shared"],
        config["image_preprocessing"]["classical"],
        config["features"],
    )
    feature_cache = load_feature_cache(
        root / str(paths["feature_cache_path"]),
        root / str(paths["feature_metadata_path"]),
        expected_feature_fingerprint=feature_fingerprint,
        expected_manifest_rows=manifest_rows,
        expected_feature_count=int(config["features"]["total_values"]),
        expected_feature_schema_version=int(config["features"]["schema_version"]),
    )
    search_results = load_classical_search_evidence(
        search_results_path,
        search_checksum_path,
        config,
    )
    _authenticate_benchmark_identities(
        manifest_rows,
        manifest_metadata,
        feature_cache,
        search_results,
    )
    evidence_candidates = validate_classical_search_evidence(search_results, config)
    gnb_evidence = [
        candidate
        for candidate in evidence_candidates
        if candidate["model_key"] == "gaussian_naive_bayes"
    ]
    candidate_plan = {
        candidate.candidate_id: candidate
        for candidate in enumerate_classical_candidates(config)
    }
    benchmark = benchmark_classical_candidates(
        feature_cache,
        manifest_rows,
        [candidate_plan[str(candidate["candidate_id"])] for candidate in gnb_evidence],
        config,
    )
    benchmark_by_id = {
        result["candidate_id"]: result for result in benchmark["candidate_results"]
    }
    enriched_candidates = []
    for candidate in gnb_evidence:
        enriched = dict(candidate)
        enriched["selection_benchmark"] = benchmark_by_id[candidate["candidate_id"]]
        enriched_candidates.append(enriched)
    selected = select_classical_family_candidate(
        enriched_candidates,
        "gaussian_naive_bayes",
        config,
    )

    completed_at = datetime.now(UTC).isoformat()
    payload: dict[str, object] = {
        "schema_version": 1,
        "status": "completed",
        "completed_at_utc": completed_at,
        "selection_scope": "training_partition_only",
        "source_identity": _source_code_identity(root),
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scikit_learn": version("scikit-learn"),
            "joblib": version("joblib"),
        },
        "manifest_fingerprint": manifest_metadata["manifest_fingerprint"],
        "split_fingerprint": manifest_metadata["split_fingerprint"],
        "feature_fingerprint": feature_cache.metadata["feature_fingerprint"],
        "feature_cache_key": feature_cache.metadata["cache_key"],
        "search_evidence_sha256": search_checksum_path.read_text(
            encoding="utf-8"
        ).split()[0],
        **benchmark,
        "selected_candidate": {
            "candidate_id": selected["candidate_id"],
            "model_key": selected["model_key"],
            "parameters": selected["parameters"],
            "summary": selected["summary"],
            "selection_benchmark": selected["selection_benchmark"],
        },
        "validation_rows_used": 0,
        "test_rows_used": 0,
    }
    _write_json_atomic(output_path, payload, replace_existing=False)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark tied GNB candidates using training features only."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
    parser.add_argument(
        "--search-results",
        type=Path,
        default=Path("reports/experiments/phase5_classical_search_results.json"),
    )
    parser.add_argument(
        "--search-checksum",
        type=Path,
        default=Path("reports/experiments/phase5_classical_search_results.sha256"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/experiments/phase5_gnb_selection_benchmark.json"),
    )
    args = parser.parse_args()
    result = run_configured_gnb_selection_benchmark(
        args.project_root,
        args.config,
        args.search_results,
        args.search_checksum,
        args.output,
    )
    print(json.dumps({"selected_candidate": result["selected_candidate"]}, indent=2))


if __name__ == "__main__":
    main()
