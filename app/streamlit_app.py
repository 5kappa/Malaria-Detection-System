"""Streamlit entry point for trusted single-image malaria classification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

from malaria_detection.artifacts import (
    fingerprint_cnn_transform_configuration,
    load_trusted_cnn_model,
    load_trusted_gaussian_naive_bayes_pipeline,
    load_trusted_random_forest_pipeline,
    load_trusted_svm_pipeline,
    resolve_trusted_artifact_paths,
)
from malaria_detection.classical.feature_cache import fingerprint_feature_configuration
from malaria_detection.config import load_config
from malaria_detection.inference import (
    InferenceResult,
    predict_classical_image,
    predict_cnn_image,
)
from malaria_detection.preprocessing import ImageDecodingError, decode_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline.json"
CLASSICAL_VALIDATION_PATH = (
    PROJECT_ROOT / "reports" / "experiments" / "phase5_classical_validation.json"
)
CNN_VALIDATION_PATH = (
    PROJECT_ROOT / "reports" / "experiments" / "phase6_cnn_stability_review.json"
)
CNN_STABILITY_PATH = (
    PROJECT_ROOT / "reports" / "experiments" / "phase6_cnn_stability.json"
)

ARTIFACT_PROFILE = "final_refit_pending_test"
FINAL_COMPLETION_PATH = (
    PROJECT_ROOT / "reports" / "experiments" / "phase10_final_evaluation_completion.json"
)
FINAL_COMPLETION_SHA256 = (
    "913f63f98e69fbaeb18f0ec23e6a21925218494ed818ef6422c9e4c3464fc42e"
)

ModelLoader = Callable[..., object]
MODEL_LOADERS: dict[str, ModelLoader] = {
    "gaussian_naive_bayes": load_trusted_gaussian_naive_bayes_pipeline,
    "random_forest": load_trusted_random_forest_pipeline,
    "svm": load_trusted_svm_pipeline,
    "cnn": load_trusted_cnn_model,
}


def validate_uploaded_image(
    filename: str,
    payload: bytes,
    config: Mapping[str, Any],
) -> Image.Image:
    """Reject invalid uploads before they reach artifact loading or inference."""
    dashboard_config = config["dashboard"]
    maximum_bytes = int(dashboard_config["maximum_upload_size_mb"]) * 1024 * 1024
    if len(payload) > maximum_bytes:
        raise ValueError(
            "Uploaded image exceeds the configured "
            f"{dashboard_config['maximum_upload_size_mb']} MB limit"
        )

    extension = Path(filename).suffix.casefold().removeprefix(".")
    if extension not in dashboard_config["allowed_upload_extensions"]:
        allowed = ", ".join(dashboard_config["allowed_upload_extensions"])
        raise ValueError(f"Uploaded image must use one of: {allowed}")

    try:
        return decode_image(payload, config["image_preprocessing"]["shared"])
    except ImageDecodingError as error:
        raise ValueError(str(error)) from error


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_cache_identity(
    model_key: str,
    config: Mapping[str, Any],
) -> str:
    """Fingerprint all files that govern whether a cached artifact is trusted."""
    paths = resolve_trusted_artifact_paths(
        model_key, config, PROJECT_ROOT, lifecycle_profile=ARTIFACT_PROFILE
    )
    manifest_path = (
        PROJECT_ROOT / str(config["paths"]["manifest_path"])
    ).resolve()
    components = (
        _sha256_path(CONFIG_PATH),
        _sha256_path(paths.artifact),
        _sha256_path(paths.metadata),
        _sha256_path(manifest_path),
        _sha256_path(manifest_path.with_suffix(".json")),
    )
    return hashlib.sha256("\n".join(components).encode("utf-8")).hexdigest()


def _load_selected_model(
    model_key: str,
    config: Mapping[str, Any],
) -> object:
    """Load only the model chosen by the dashboard selector."""
    try:
        loader = MODEL_LOADERS[model_key]
    except KeyError as error:
        raise ValueError(f"Unknown dashboard model key: {model_key}") from error
    return loader(config, PROJECT_ROOT, lifecycle_profile=ARTIFACT_PROFILE)


@st.cache_resource(show_spinner=False)
def _load_cached_model(model_key: str, cache_identity: str) -> object:
    """Cache a model only while its config and artifact bytes are unchanged."""
    del cache_identity
    return _load_selected_model(model_key, load_config(CONFIG_PATH))


def _predict_selected_model(
    model_key: str,
    model: object,
    image: Image.Image,
    config: Mapping[str, Any],
) -> InferenceResult:
    if model_key == "cnn":
        return predict_cnn_image(model, image, config)  # type: ignore[arg-type]
    if model_key in {"gaussian_naive_bayes", "random_forest", "svm"}:
        return predict_classical_image(  # type: ignore[arg-type]
            model_key,
            model,
            image,
            config,
        )
    raise ValueError(f"Unknown dashboard model key: {model_key}")


def _load_validation_metrics(model_key: str) -> tuple[float, float]:
    if model_key == "cnn":
        review = json.loads(CNN_VALIDATION_PATH.read_text(encoding="utf-8"))
        source_evidence = review["source_evidence"]
        expected_source_path = CNN_STABILITY_PATH.relative_to(PROJECT_ROOT).as_posix()
        if source_evidence["path"] != expected_source_path:
            raise ValueError("CNN validation evidence points to an unexpected report")
        if _sha256_path(CNN_STABILITY_PATH) != source_evidence["sha256"]:
            raise ValueError("CNN validation report does not match its reviewed checksum")

        report = json.loads(CNN_STABILITY_PATH.read_text(encoding="utf-8"))
        if report.get("status") != "complete" or (
            report.get("test_partition_opened") is not False
        ):
            raise ValueError("CNN validation report is incomplete or opened test data")
        seed_42_runs = [run for run in report["runs"] if run.get("seed") == 42]
        if len(seed_42_runs) != 1:
            raise ValueError("CNN validation report must contain exactly one seed-42 run")
        reviewed_seed_42 = [
            record
            for record in review["checkpoint_evidence"]
            if record.get("seed") == 42
        ]
        if len(reviewed_seed_42) != 1 or (
            seed_42_runs[0]["checkpoint_sha256"] != reviewed_seed_42[0]["sha256"]
        ):
            raise ValueError("CNN seed-42 validation evidence is not the reviewed model")
        metrics = seed_42_runs[0]["validation_metrics"]
        return float(metrics["recall"]), float(metrics["f1"])

    report = json.loads(CLASSICAL_VALIDATION_PATH.read_text(encoding="utf-8"))
    for model_record in report["models"]:
        if model_record["model_key"] == model_key:
            metrics = model_record["metrics"]
            return float(metrics["recall"]), float(metrics["f1"])
    raise ValueError(f"Validation metrics are missing for {model_key}")


def model_input_identity(
    model_key: str,
    config: Mapping[str, Any],
) -> tuple[str, str]:
    """Return the compatibility identity already enforced by artifact loading."""
    if model_key == "cnn":
        return (
            "CNN transform fingerprint",
            fingerprint_cnn_transform_configuration(config),
        )
    if model_key in {"gaussian_naive_bayes", "random_forest", "svm"}:
        return (
            "Classical feature fingerprint",
            fingerprint_feature_configuration(
                config["image_preprocessing"]["shared"],
                config["image_preprocessing"]["classical"],
                config["features"],
            ),
        )
    raise ValueError(f"Unknown dashboard model key: {model_key}")


def _load_final_test_metrics(
    model_key: str,
    config: Mapping[str, Any],
) -> tuple[float, float, int]:
    """Bind reviewed saved metrics to the selected final pair without inference."""
    payload = FINAL_COMPLETION_PATH.read_bytes()
    if hashlib.sha256(payload).hexdigest() != FINAL_COMPLETION_SHA256:
        raise ValueError("Final-test completion evidence checksum mismatch")
    report = json.loads(payload)
    if report["status"] != "complete" or report["replay"]["status"] != "verified":
        raise ValueError("Final-test evaluation and replay must be complete")
    if report["config_sha256"] != _sha256_path(CONFIG_PATH):
        raise ValueError("Configuration differs from final-test evaluation evidence")
    paths = resolve_trusted_artifact_paths(
        model_key, config, PROJECT_ROOT, lifecycle_profile=ARTIFACT_PROFILE
    )
    pair = report["artifact_pairs"][model_key]
    if _sha256_path(paths.artifact) != pair["artifact_sha256"]:
        raise ValueError("Selected final model differs from final-test evaluation evidence")
    metadata_bytes = paths.metadata.read_bytes()
    if hashlib.sha256(metadata_bytes).hexdigest() != pair["metadata_sha256"]:
        raise ValueError("Selected final metadata differs from final-test evaluation evidence")
    metadata = json.loads(metadata_bytes)
    for field in ("manifest_fingerprint", "split_fingerprint"):
        if metadata[field] != report[field]:
            raise ValueError(f"Final-test evidence has a mismatched {field}")
    record = report["models"][model_key]
    count = record["record_count"]
    if count != report["final_refit_plan"]["test_record_count"] or (
        count != report["replay"]["record_count_per_model"]
    ):
        raise ValueError("Final-test evidence and replay record counts differ")
    metrics = record["metrics"]
    return float(metrics["recall"]), float(metrics["f1"]), int(count)


def _render_result(
    result: InferenceResult,
    config: Mapping[str, Any],
    final_test_metrics: tuple[float, float, int],
) -> None:
    dashboard_config = config["dashboard"]
    st.subheader("Prediction")
    first_column, second_column = st.columns(2)
    first_column.metric("Predicted class", result.predicted_class)
    second_column.metric(
        str(dashboard_config["score_label"]),
        f"{result.model_score:.4f}",
    )
    if result.predicted_class == "Parasitized":
        st.warning(
            "The selected model classified this cell as Parasitized. This is an "
            "educational model output, not a clinical diagnosis."
        )

    with st.expander("Model details"):
        validation_recall, validation_f1 = _load_validation_metrics(result.model_key)
        identity_label, input_identity = model_input_identity(result.model_key, config)
        st.write(f"Score type: `{result.score_type}`")
        boundary = (
            "Native class comparison"
            if result.decision_boundary is None
            else str(result.decision_boundary)
        )
        st.write(f"Decision boundary: `{boundary}`")
        lifecycle = config["artifacts"]["lifecycle_profiles"][ARTIFACT_PROFILE]
        st.write(f"Artifact role: `{lifecycle['artifact_role']}`")
        st.write(f"Training scope: `{lifecycle['training_scope']}`")
        st.write(f"Saved artifact lifecycle profile: `{ARTIFACT_PROFILE}`")
        st.write(
            "Historical development-model validation metrics below do not "
            "evaluate this final refit."
        )
        st.write(f"Development validation recall: `{validation_recall:.4f}`")
        st.write(f"Development validation F1: `{validation_f1:.4f}`")
        final_recall, final_f1, test_count = final_test_metrics
        st.write(f"Final-test recall: `{final_recall:.4f}`")
        st.write(f"Final-test F1: `{final_f1:.4f}`")
        st.write(f"Final-test images: `{test_count}`")
        st.write("Evaluation status: `complete; fresh-process replay verified`")
        st.write(
            "Evidence: `reports/experiments/phase10_final_evaluation_completion.json`. "
            "Saved artifact lifecycle fields retain their historical publication state."
        )
        st.write("No bootstrap confidence intervals were computed.")
        if dashboard_config["show_inference_latency"]:
            st.write(f"Inference latency: `{result.elapsed_seconds:.4f} seconds`")
        st.write(f"{identity_label}: `{input_identity}`")
        st.write(f"Configuration file identity: `{_sha256_path(CONFIG_PATH)}`")
        st.write(
            "Score interpretation: this native model score is uncalibrated and "
            "must not be interpreted as diagnostic confidence."
        )


def _render_selected_model_error(error: Exception) -> None:
    st.error(
        f"The selected model could not produce a prediction: {error}. "
        "No fallback model was used."
    )


def main() -> None:
    st.set_page_config(page_title="Malaria Detection System", page_icon="🔬")
    try:
        config = load_config(CONFIG_PATH)
    except (OSError, TypeError, ValueError, KeyError) as error:
        st.error(f"The application configuration could not be loaded: {error}")
        return

    dashboard_config = config["dashboard"]
    st.title(str(config["project"]["name"]))
    st.warning(str(dashboard_config["disclaimer"]))
    st.write(str(dashboard_config["segmented_cell_requirement"]))

    model_keys = dashboard_config["model_selector"]["model_keys"]
    selected_model = st.selectbox(
        "Model",
        model_keys,
        format_func=lambda key: config["models"][key]["display_name"],
    )
    uploaded_file = st.file_uploader(
        "Cell image",
        type=dashboard_config["allowed_upload_extensions"],
    )
    if uploaded_file is None:
        return

    try:
        image = validate_uploaded_image(
            uploaded_file.name,
            uploaded_file.getvalue(),
            config,
        )
    except ValueError as error:
        st.error(f"The uploaded image is invalid: {error}")
        return

    st.image(image, caption="Validated segmented cell image", width="content")
    if not st.button("Run prediction", type="primary"):
        return

    try:
        with st.spinner(f"Loading {config['models'][selected_model]['display_name']}…"):
            final_test_metrics = _load_final_test_metrics(selected_model, config)
            cache_identity = artifact_cache_identity(selected_model, config)
            model = _load_cached_model(selected_model, cache_identity)
            result = _predict_selected_model(selected_model, model, image, config)
        _render_result(result, config, final_test_metrics)
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as error:
        _render_selected_model_error(error)


if __name__ == "__main__":
    main()
