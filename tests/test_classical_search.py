from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import malaria_detection.classical.classical_search as classical_search_module
from malaria_detection.classical.classical_search import (
    SearchCandidate,
    enumerate_classical_candidates,
    load_classical_search_evidence,
    run_classical_searches,
    run_configured_classical_searches,
    select_advancing_classical_model_key,
    select_classical_family_candidate,
    select_svm_candidate,
    select_svm_from_search_results,
    validate_classical_search_evidence,
)
from malaria_detection.classical.feature_cache import FeatureCache
from malaria_detection.config import load_config
from malaria_detection.dataset.folds import (
    FoldAssignments,
    build_training_fold_assignments,
)


def _config() -> dict:
    return load_config("configs/pipeline.json")


REVIEWED_RESULTS_PATH = Path(
    "reports/experiments/phase5_classical_search_results.json"
)
REVIEWED_CHECKSUM_PATH = Path(
    "reports/experiments/phase5_classical_search_results.sha256"
)
REVIEWED_SELECTION_PATH = Path("reports/experiments/phase5_svm_selection.json")
REVIEWED_SELECTION_CHECKSUM_PATH = Path(
    "reports/experiments/phase5_svm_selection.sha256"
)
REVIEWED_CLASSICAL_SELECTION_PATH = Path(
    "reports/experiments/phase5_classical_selection.json"
)
REVIEWED_CLASSICAL_SELECTION_CHECKSUM_PATH = Path(
    "reports/experiments/phase5_classical_selection.sha256"
)
REVIEWED_GNB_BENCHMARK_PATH = Path(
    "reports/experiments/phase5_gnb_selection_benchmark.json"
)


def test_enumerate_classical_candidates_locks_counts_and_rf_sample() -> None:
    first = enumerate_classical_candidates(_config())
    second = enumerate_classical_candidates(_config())

    assert first == second
    assert len(first) == 58
    assert sum(candidate.model_key == "gaussian_naive_bayes" for candidate in first) == 7
    assert sum(candidate.model_key == "random_forest" for candidate in first) == 30
    assert sum(candidate.model_key == "svm" for candidate in first) == 21
    rf_parameters = [
        tuple(sorted(candidate.parameters.items()))
        for candidate in first
        if candidate.model_key == "random_forest"
    ]
    assert len(set(rf_parameters)) == 30
    assert sum(candidate.svm_branch == "linear" for candidate in first) == 5
    assert sum(candidate.svm_branch == "rbf" for candidate in first) == 16


def test_select_svm_candidate_uses_f1_inside_recall_window() -> None:
    candidates = [
        {
            "candidate_id": "svm-a",
            "svm_branch": "linear",
            "summary": {
                "mean_recall": 0.900,
                "mean_f1": 0.800,
                "recall_variability": 0.03,
            },
        },
        {
            "candidate_id": "svm-b",
            "svm_branch": "rbf",
            "summary": {
                "mean_recall": 0.896,
                "mean_f1": 0.801,
                "recall_variability": 0.03,
            },
        },
    ]

    selected = select_svm_candidate(candidates, _config())

    assert selected["candidate_id"] == "svm-b"


def test_select_svm_candidate_includes_exact_recall_window_lower_bound() -> None:
    candidates = [
        {
            "candidate_id": "svm-a",
            "svm_branch": "linear",
            "summary": {
                "mean_recall": 1.0,
                "mean_f1": 0.800,
                "recall_variability": 0.03,
            },
        },
        {
            "candidate_id": "svm-b",
            "svm_branch": "rbf",
            "summary": {
                "mean_recall": 0.995,
                "mean_f1": 0.801,
                "recall_variability": 0.03,
            },
        },
    ]

    selected = select_svm_candidate(candidates, _config())

    assert selected["candidate_id"] == "svm-b"


def test_select_svm_candidate_excludes_candidates_outside_recall_window() -> None:
    candidates = [
        {
            "candidate_id": "svm-a",
            "svm_branch": "linear",
            "summary": {
                "mean_recall": 0.900,
                "mean_f1": 0.800,
                "recall_variability": 0.03,
            },
        },
        {
            "candidate_id": "svm-b",
            "svm_branch": "rbf",
            "summary": {
                "mean_recall": 0.894,
                "mean_f1": 0.950,
                "recall_variability": 0.01,
            },
        },
    ]

    selected = select_svm_candidate(candidates, _config())

    assert selected["candidate_id"] == "svm-a"


def test_select_svm_candidate_breaks_f1_tie_with_recall_variability() -> None:
    candidates = [
        {
            "candidate_id": "svm-a",
            "svm_branch": "linear",
            "summary": {
                "mean_recall": 0.900,
                "mean_f1": 0.800,
                "recall_variability": 0.03,
            },
        },
        {
            "candidate_id": "svm-b",
            "svm_branch": "rbf",
            "summary": {
                "mean_recall": 0.896,
                "mean_f1": 0.800,
                "recall_variability": 0.02,
            },
        },
    ]

    selected = select_svm_candidate(candidates, _config())

    assert selected["candidate_id"] == "svm-b"


def test_select_svm_candidate_prefers_linear_when_metrics_tie() -> None:
    candidates = [
        {
            "candidate_id": "svm-rbf",
            "svm_branch": "rbf",
            "summary": {
                "mean_recall": 0.900,
                "mean_f1": 0.800,
                "recall_variability": 0.03,
            },
        },
        {
            "candidate_id": "svm-linear",
            "svm_branch": "linear",
            "summary": {
                "mean_recall": 0.900,
                "mean_f1": 0.800,
                "recall_variability": 0.03,
            },
        },
    ]

    selected = select_svm_candidate(candidates, _config())

    assert selected["candidate_id"] == "svm-linear"


def test_select_svm_candidate_breaks_same_branch_tie_by_serialized_parameters() -> None:
    candidates = [
        {
            "candidate_id": f"svm-rbf-c-{c_value}",
            "svm_branch": "rbf",
            "parameters": {"C": c_value, "gamma": 0.01},
            "summary": {
                "mean_recall": 0.900,
                "mean_f1": 0.800,
                "recall_variability": 0.03,
            },
        }
        for c_value in (100, 10)
    ]

    selected = select_svm_candidate(candidates, _config())

    assert selected["candidate_id"] == "svm-rbf-c-10"


def test_reviewed_classical_evidence_selects_locked_svm_candidate() -> None:
    results = load_classical_search_evidence(
        REVIEWED_RESULTS_PATH,
        REVIEWED_CHECKSUM_PATH,
        _config(),
    )

    selected = select_svm_from_search_results(results, _config())

    assert selected["candidate_id"] == "svm-rbf-12"
    assert selected["svm_branch"] == "rbf"
    assert selected["parameters"] == {"C": 10, "gamma": 0.01}


def test_reviewed_svm_selection_record_matches_code_and_checksum() -> None:
    config = _config()
    results = load_classical_search_evidence(
        REVIEWED_RESULTS_PATH,
        REVIEWED_CHECKSUM_PATH,
        config,
    )
    selected = select_svm_from_search_results(results, config)
    selection_record = json.loads(REVIEWED_SELECTION_PATH.read_text(encoding="utf-8"))
    expected_checksum = REVIEWED_SELECTION_CHECKSUM_PATH.read_text(
        encoding="utf-8"
    ).split()[0]

    assert selection_record["selection_policy"] == config["models"]["svm"][
        "search"
    ]["selection_policy"]
    assert selection_record["selected_candidate"]["candidate_id"] == selected[
        "candidate_id"
    ]
    assert selection_record["selected_candidate"]["parameters"] == selected[
        "parameters"
    ]
    assert hashlib.sha256(REVIEWED_SELECTION_PATH.read_bytes()).hexdigest() == (
        expected_checksum
    )


def test_reviewed_evidence_selects_rf_and_advances_svm_but_defers_gnb() -> None:
    config = _config()
    results = load_classical_search_evidence(
        REVIEWED_RESULTS_PATH,
        REVIEWED_CHECKSUM_PATH,
        config,
    )
    candidates = validate_classical_search_evidence(results, config)
    gnb_candidates = [
        candidate
        for candidate in candidates
        if candidate["model_key"] == "gaussian_naive_bayes"
    ]
    rf_candidates = [
        candidate
        for candidate in candidates
        if candidate["model_key"] == "random_forest"
    ]

    with pytest.raises(ValueError, match="inference-latency and artifact-size"):
        select_classical_family_candidate(
            gnb_candidates,
            "gaussian_naive_bayes",
            config,
        )
    selected_rf = select_classical_family_candidate(
        rf_candidates,
        "random_forest",
        config,
    )

    assert selected_rf["candidate_id"] == "random_forest-22"
    assert select_advancing_classical_model_key(candidates, config) == "svm"


def test_select_classical_family_candidate_uses_benchmark_tie_breakers() -> None:
    candidates = [
        {
            "candidate_id": candidate_id,
            "model_key": "gaussian_naive_bayes",
            "parameters": {"var_smoothing": var_smoothing},
            "summary": {
                "mean_recall": 0.80,
                "mean_f1": 0.75,
                "recall_variability": 0.02,
            },
            "selection_benchmark": {
                "mean_inference_latency_seconds": latency,
                "serialized_artifact_bytes": artifact_bytes,
            },
        }
        for candidate_id, var_smoothing, latency, artifact_bytes in (
            ("gnb-slower", 1e-12, 0.002, 100),
            ("gnb-larger", 1e-11, 0.001, 200),
            ("gnb-selected", 1e-10, 0.001, 100),
        )
    ]

    selected = select_classical_family_candidate(
        candidates,
        "gaussian_naive_bayes",
        _config(),
    )

    assert selected["candidate_id"] == "gnb-selected"


def test_reviewed_classical_selection_record_matches_authenticated_evidence() -> None:
    config = _config()
    results = load_classical_search_evidence(
        REVIEWED_RESULTS_PATH,
        REVIEWED_CHECKSUM_PATH,
        config,
    )
    candidates = validate_classical_search_evidence(results, config)
    record = json.loads(REVIEWED_CLASSICAL_SELECTION_PATH.read_text(encoding="utf-8"))
    gnb_benchmark = json.loads(REVIEWED_GNB_BENCHMARK_PATH.read_text(encoding="utf-8"))
    expected_checksum = REVIEWED_CLASSICAL_SELECTION_CHECKSUM_PATH.read_text(
        encoding="utf-8"
    ).split()[0]
    benchmark_by_id = {
        candidate["candidate_id"]: candidate
        for candidate in gnb_benchmark["candidate_results"]
    }
    enriched_gnb_candidates = []
    for candidate in candidates:
        if candidate["model_key"] != "gaussian_naive_bayes":
            continue
        enriched = dict(candidate)
        enriched["selection_benchmark"] = benchmark_by_id[candidate["candidate_id"]]
        enriched_gnb_candidates.append(enriched)
    selected_gnb = select_classical_family_candidate(
        enriched_gnb_candidates,
        "gaussian_naive_bayes",
        config,
    )
    selected_rf = select_classical_family_candidate(
        [
            candidate
            for candidate in candidates
            if candidate["model_key"] == "random_forest"
        ],
        "random_forest",
        config,
    )

    assert hashlib.sha256(REVIEWED_CLASSICAL_SELECTION_PATH.read_bytes()).hexdigest() == (
        expected_checksum
    )
    assert record["selected_candidates"]["random_forest"]["candidate_id"] == (
        selected_rf["candidate_id"]
    )
    assert record["selected_candidates"]["gaussian_naive_bayes"]["candidate_id"] == (
        selected_gnb["candidate_id"]
    )
    assert record["source_evidence"]["gnb_benchmark_sha256"] == hashlib.sha256(
        REVIEWED_GNB_BENCHMARK_PATH.read_bytes()
    ).hexdigest()
    assert record["advancing_classical_model"]["model_key"] == (
        select_advancing_classical_model_key(candidates, config)
    )


def test_classical_evidence_rejects_candidate_missing_one_fold() -> None:
    results = json.loads(REVIEWED_RESULTS_PATH.read_text(encoding="utf-8"))
    svm_candidate = next(
        candidate for candidate in results["candidates"] if candidate["model_key"] == "svm"
    )
    svm_candidate["folds"].pop()

    with pytest.raises(ValueError, match="does not contain all 5 folds"):
        validate_classical_search_evidence(results, _config())


def test_classical_evidence_rejects_bytes_not_matching_checksum(tmp_path) -> None:
    results_path = tmp_path / REVIEWED_RESULTS_PATH.name
    checksum_path = tmp_path / REVIEWED_CHECKSUM_PATH.name
    results_path.write_bytes(REVIEWED_RESULTS_PATH.read_bytes() + b" ")
    checksum_path.write_bytes(REVIEWED_CHECKSUM_PATH.read_bytes())

    with pytest.raises(ValueError, match="does not match its SHA-256 record"):
        load_classical_search_evidence(results_path, checksum_path, _config())


def test_run_classical_searches_uses_only_persisted_training_folds(tmp_path) -> None:
    config = _config()
    manifest_ids = tuple(f"train-{index}.png" for index in range(20)) + (
        "validation.png",
        "test.png",
    )
    labels = np.asarray([index % 2 for index in range(20)] + [1, 0], dtype=np.int64)
    features = np.asarray(
        [[float(label), float(index), float(label * 2)] for index, label in enumerate(labels)],
        dtype=np.float64,
    )
    rows = [
        {
            "relative_path": record_id,
            "label": int(labels[index]),
            "canonical_patient_id": f"patient-{index // 2}",
            "sha256": f"{index + 1:064x}",
            "leakage_group_id": f"group-{index // 2}",
            "partition": "train" if index < 20 else record_id.removesuffix(".png"),
        }
        for index, record_id in enumerate(manifest_ids)
    ]
    assignments = build_training_fold_assignments(
        rows,
        config["cross_validation"],
    )
    feature_cache = FeatureCache(
        features=features,
        labels=labels,
        manifest_ids=manifest_ids,
        metadata={
            "feature_fingerprint": "1" * 64,
            "cache_key": "2" * 64,
            "content_fingerprint": "3" * 64,
        },
    )
    fold_artifact = FoldAssignments(
        assignments=assignments,
        metadata={
            "manifest_fingerprint": "4" * 64,
            "split_fingerprint": "5" * 64,
            "content_fingerprint": "6" * 64,
        },
    )
    candidate = SearchCandidate(
        candidate_id="gaussian_naive_bayes-test",
        model_key="gaussian_naive_bayes",
        svm_branch=None,
        parameters={"var_smoothing": 1e-9},
    )
    results_path = tmp_path / "classical_search_results.json"

    result = run_classical_searches(
        feature_cache,
        fold_artifact,
        config,
        results_path,
        candidates=[candidate],
        source_identity={"source_code_fingerprint": "7" * 64},
    )

    assert result["status"] == "completed"
    assert result["candidate_count"] == 1
    assert result["fit_count"] == 5
    assert result["training_record_count"] == 20
    candidate_result = result["candidates"][0]
    assert candidate_result["summary"]["status"] == "completed"
    assert len(candidate_result["folds"]) == 5
    assert all(
        fold["fit_record_count"] + fold["validation_record_count"] == 20
        for fold in candidate_result["folds"]
    )
    assert json.loads(results_path.read_text(encoding="utf-8")) == result


def test_run_classical_searches_resumes_only_unfinished_folds(tmp_path) -> None:
    config = _config()
    manifest_ids = tuple(f"train-{index}.png" for index in range(20))
    labels = np.asarray([index % 2 for index in range(20)], dtype=np.int64)
    features = np.asarray(
        [[float(label), float(index), float(label * 2)] for index, label in enumerate(labels)],
        dtype=np.float64,
    )
    rows = [
        {
            "relative_path": record_id,
            "label": int(labels[index]),
            "canonical_patient_id": f"patient-{index // 2}",
            "sha256": f"{index + 1:064x}",
            "leakage_group_id": f"group-{index // 2}",
            "partition": "train",
        }
        for index, record_id in enumerate(manifest_ids)
    ]
    feature_cache = FeatureCache(
        features=features,
        labels=labels,
        manifest_ids=manifest_ids,
        metadata={
            "feature_fingerprint": "1" * 64,
            "cache_key": "2" * 64,
            "content_fingerprint": "3" * 64,
        },
    )
    fold_artifact = FoldAssignments(
        assignments=build_training_fold_assignments(
            rows,
            config["cross_validation"],
        ),
        metadata={
            "manifest_fingerprint": "4" * 64,
            "split_fingerprint": "5" * 64,
            "content_fingerprint": "6" * 64,
        },
    )
    candidate = SearchCandidate(
        candidate_id="gaussian_naive_bayes-test",
        model_key="gaussian_naive_bayes",
        svm_branch=None,
        parameters={"var_smoothing": 1e-9},
    )
    results_path = tmp_path / "classical_search_results.json"
    source_identity = {"source_code_fingerprint": "7" * 64}
    run_classical_searches(
        feature_cache,
        fold_artifact,
        config,
        results_path,
        candidates=[candidate],
        source_identity=source_identity,
    )
    checkpoint = json.loads(results_path.read_text(encoding="utf-8"))
    checkpoint["status"] = "running"
    checkpoint["completed_at_utc"] = None
    checkpoint["candidates"][0]["folds"] = checkpoint["candidates"][0]["folds"][:2]
    checkpoint["candidates"][0]["summary"] = None
    results_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    progress: list[tuple[int, int, str, int]] = []

    resumed = run_classical_searches(
        feature_cache,
        fold_artifact,
        config,
        results_path,
        candidates=[candidate],
        source_identity=source_identity,
        progress_callback=lambda *event: progress.append(event),
        resume=True,
    )

    assert resumed["status"] == "completed"
    assert len(resumed["candidates"][0]["folds"]) == 5
    assert [event[0] for event in progress] == [3, 4, 5]
    assert len(resumed["resume_events"]) == 1


def test_run_classical_searches_rejects_changed_plan_on_resume(tmp_path) -> None:
    config = _config()
    manifest_ids = tuple(f"train-{index}.png" for index in range(20))
    labels = np.asarray([index % 2 for index in range(20)], dtype=np.int64)
    feature_cache = FeatureCache(
        features=np.arange(60, dtype=np.float64).reshape(20, 3),
        labels=labels,
        manifest_ids=manifest_ids,
        metadata={
            "feature_fingerprint": "1" * 64,
            "cache_key": "2" * 64,
            "content_fingerprint": "3" * 64,
        },
    )
    rows = [
        {
            "relative_path": record_id,
            "label": int(labels[index]),
            "leakage_group_id": f"group-{index // 2}",
            "partition": "train",
        }
        for index, record_id in enumerate(manifest_ids)
    ]
    fold_artifact = FoldAssignments(
        assignments=build_training_fold_assignments(
            rows,
            config["cross_validation"],
        ),
        metadata={
            "manifest_fingerprint": "4" * 64,
            "split_fingerprint": "5" * 64,
            "content_fingerprint": "6" * 64,
        },
    )
    original = SearchCandidate(
        candidate_id="same-name",
        model_key="gaussian_naive_bayes",
        svm_branch=None,
        parameters={"var_smoothing": 1e-9},
    )
    changed = SearchCandidate(
        candidate_id="same-name",
        model_key="gaussian_naive_bayes",
        svm_branch=None,
        parameters={"var_smoothing": 1e-6},
    )
    results_path = tmp_path / "classical_search_results.json"
    run_classical_searches(
        feature_cache,
        fold_artifact,
        config,
        results_path,
        candidates=[original],
    )

    with pytest.raises(ValueError, match="different candidate plan fingerprint"):
        run_classical_searches(
            feature_cache,
            fold_artifact,
            config,
            results_path,
            candidates=[changed],
            resume=True,
        )


def test_run_classical_searches_rejects_changed_source_on_resume(tmp_path) -> None:
    config = _config()
    manifest_ids = tuple(f"train-{index}.png" for index in range(20))
    labels = np.asarray([index % 2 for index in range(20)], dtype=np.int64)
    feature_cache = FeatureCache(
        features=np.arange(60, dtype=np.float64).reshape(20, 3),
        labels=labels,
        manifest_ids=manifest_ids,
        metadata={
            "feature_fingerprint": "1" * 64,
            "cache_key": "2" * 64,
            "content_fingerprint": "3" * 64,
        },
    )
    rows = [
        {
            "relative_path": record_id,
            "label": int(labels[index]),
            "leakage_group_id": f"group-{index // 2}",
            "partition": "train",
        }
        for index, record_id in enumerate(manifest_ids)
    ]
    fold_artifact = FoldAssignments(
        assignments=build_training_fold_assignments(
            rows,
            config["cross_validation"],
        ),
        metadata={
            "manifest_fingerprint": "4" * 64,
            "split_fingerprint": "5" * 64,
            "content_fingerprint": "6" * 64,
        },
    )
    candidate = SearchCandidate(
        candidate_id="gaussian-naive-bayes-test",
        model_key="gaussian_naive_bayes",
        svm_branch=None,
        parameters={"var_smoothing": 1e-9},
    )
    results_path = tmp_path / "classical_search_results.json"
    run_classical_searches(
        feature_cache,
        fold_artifact,
        config,
        results_path,
        candidates=[candidate],
        source_identity={"source_code_fingerprint": "7" * 64},
    )

    with pytest.raises(ValueError, match="different source identity"):
        run_classical_searches(
            feature_cache,
            fold_artifact,
            config,
            results_path,
            candidates=[candidate],
            source_identity={"source_code_fingerprint": "8" * 64},
            resume=True,
        )


def test_resume_preserves_unvisited_checkpoint_candidates(
    tmp_path,
    monkeypatch,
) -> None:
    config = _config()
    manifest_ids = tuple(f"train-{index}.png" for index in range(20))
    labels = np.asarray([index % 2 for index in range(20)], dtype=np.int64)
    feature_cache = FeatureCache(
        features=np.arange(60, dtype=np.float64).reshape(20, 3),
        labels=labels,
        manifest_ids=manifest_ids,
        metadata={
            "feature_fingerprint": "1" * 64,
            "cache_key": "2" * 64,
            "content_fingerprint": "3" * 64,
        },
    )
    rows = [
        {
            "relative_path": record_id,
            "label": int(labels[index]),
            "leakage_group_id": f"group-{index // 2}",
            "partition": "train",
        }
        for index, record_id in enumerate(manifest_ids)
    ]
    fold_artifact = FoldAssignments(
        assignments=build_training_fold_assignments(
            rows,
            config["cross_validation"],
        ),
        metadata={
            "manifest_fingerprint": "4" * 64,
            "split_fingerprint": "5" * 64,
            "content_fingerprint": "6" * 64,
        },
    )
    candidates = [
        SearchCandidate(
            candidate_id=f"gaussian-naive-bayes-{index}",
            model_key="gaussian_naive_bayes",
            svm_branch=None,
            parameters={"var_smoothing": smoothing},
        )
        for index, smoothing in enumerate((1e-9, 1e-8, 1e-7), start=1)
    ]
    results_path = tmp_path / "classical_search_results.json"
    source_identity = {"source_code_fingerprint": "7" * 64}
    run_classical_searches(
        feature_cache,
        fold_artifact,
        config,
        results_path,
        candidates=candidates,
        source_identity=source_identity,
    )
    checkpoint = json.loads(results_path.read_text(encoding="utf-8"))
    checkpoint["status"] = "running"
    checkpoint["completed_at_utc"] = None
    checkpoint["candidates"][1]["folds"] = checkpoint["candidates"][1]["folds"][:2]
    checkpoint["candidates"][1]["summary"] = None
    expected_partial = copy.deepcopy(checkpoint["candidates"][1])
    expected_later = copy.deepcopy(checkpoint["candidates"][2])
    results_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    def interrupt_before_next_unfinished_fit(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        classical_search_module,
        "build_classical_pipeline",
        interrupt_before_next_unfinished_fit,
    )
    with pytest.raises(KeyboardInterrupt):
        run_classical_searches(
            feature_cache,
            fold_artifact,
            config,
            results_path,
            candidates=candidates,
            source_identity=source_identity,
            resume=True,
        )

    preserved = json.loads(results_path.read_text(encoding="utf-8"))
    assert len(preserved["candidates"]) == 3
    assert preserved["candidates"][1] == expected_partial
    assert preserved["candidates"][2] == expected_later


def test_configured_search_rejects_result_path_matching_protected_input(
    tmp_path,
    monkeypatch,
) -> None:
    config = copy.deepcopy(_config())
    protected_path = tmp_path / "feature_metadata.json"
    protected_path.write_text("protected metadata\n", encoding="utf-8")
    config["paths"]["feature_metadata_path"] = protected_path.name
    config["paths"]["classical_search_results_path"] = protected_path.name
    config_path = tmp_path / "pipeline.json"
    config_path.write_text("{}\n", encoding="utf-8")
    original_bytes = protected_path.read_bytes()
    monkeypatch.setattr(classical_search_module, "load_config", lambda _path: config)

    with pytest.raises(
        ValueError,
        match="results path must be distinct from the feature metadata input",
    ):
        run_configured_classical_searches(tmp_path, config_path)

    assert protected_path.read_bytes() == original_bytes


def test_configured_search_rejects_filesystem_alias_of_protected_input(
    tmp_path,
    monkeypatch,
) -> None:
    config = copy.deepcopy(_config())
    protected_path = tmp_path / "feature_metadata.json"
    protected_path.write_text("protected metadata\n", encoding="utf-8")
    results_path = tmp_path / "search_results.json"
    results_path.write_text("existing results\n", encoding="utf-8")
    config["paths"]["feature_metadata_path"] = protected_path.name
    config["paths"]["classical_search_results_path"] = results_path.name
    config_path = tmp_path / "pipeline.json"
    config_path.write_text("{}\n", encoding="utf-8")
    original_results_bytes = results_path.read_bytes()
    aliased_paths = {protected_path.resolve(), results_path.resolve()}
    original_filesystem_identity = classical_search_module._filesystem_identity

    def filesystem_identity_with_alias(path):
        if path.resolve() in aliased_paths:
            return 1, 1
        return original_filesystem_identity(path)

    monkeypatch.setattr(classical_search_module, "load_config", lambda _path: config)
    monkeypatch.setattr(
        classical_search_module,
        "_filesystem_identity",
        filesystem_identity_with_alias,
    )

    with pytest.raises(
        ValueError,
        match="results path must be distinct from the feature metadata input",
    ):
        run_configured_classical_searches(tmp_path, config_path)

    assert results_path.read_bytes() == original_results_bytes
