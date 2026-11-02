from __future__ import annotations

import copy
import json

import numpy as np
import pytest

import malaria_detection.classical_search as classical_search_module
from malaria_detection.classical_search import (
    SearchCandidate,
    enumerate_classical_candidates,
    run_classical_searches,
    run_configured_classical_searches,
)
from malaria_detection.config import load_config
from malaria_detection.feature_cache import FeatureCache
from malaria_detection.folds import FoldAssignments, build_training_fold_assignments


def _config() -> dict:
    return load_config("configs/pipeline.json")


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
