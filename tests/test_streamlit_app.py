from copy import deepcopy
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import streamlit_app
from malaria_detection.artifacts import ArtifactPaths
from malaria_detection.config import load_config
from malaria_detection.inference import InferenceResult


@pytest.fixture
def pipeline_config() -> dict:
    return load_config(Path("configs/pipeline.json"))


def _png_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (12, 10), color=(10, 20, 30)).save(output, format="PNG")
    return output.getvalue()


def _parasitized_result_app() -> None:
    from pathlib import Path

    from app.streamlit_app import _render_result
    from malaria_detection.config import load_config
    from malaria_detection.inference import InferenceResult

    result = InferenceResult(
        model_key="svm",
        predicted_class="Parasitized",
        predicted_label=1,
        model_score=0.2,
        score_type="decision_margin",
        decision_boundary=0.0,
        calibrated=False,
        elapsed_seconds=0.01,
    )
    _render_result(result, load_config(Path("configs/pipeline.json")))


def _selected_model_error_app() -> None:
    from app.streamlit_app import _render_selected_model_error

    _render_selected_model_error(ValueError("artifact is missing"))


def test_validate_uploaded_image_returns_canonical_rgb_image(
    pipeline_config: dict,
) -> None:
    image = streamlit_app.validate_uploaded_image(
        "cell.PNG",
        _png_bytes(),
        pipeline_config,
    )

    assert image.mode == "RGB"
    assert image.size == (12, 10)


def test_validate_uploaded_image_rejects_size_before_decoding(
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        streamlit_app,
        "decode_image",
        lambda *_args: pytest.fail("oversized input should not be decoded"),
    )

    with pytest.raises(ValueError, match="10 MB limit"):
        streamlit_app.validate_uploaded_image(
            "cell.png",
            b"x" * (10 * 1024 * 1024 + 1),
            pipeline_config,
        )


def test_validate_uploaded_image_rejects_unapproved_extension_before_decoding(
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        streamlit_app,
        "decode_image",
        lambda *_args: pytest.fail("unapproved input should not be decoded"),
    )

    with pytest.raises(ValueError, match="png, jpg, jpeg"):
        streamlit_app.validate_uploaded_image(
            "cell.gif",
            b"small",
            pipeline_config,
        )


def test_load_selected_model_calls_only_selected_loader(
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected_model = object()
    calls: list[str] = []

    def selected_loader(config: object, project_root: Path) -> object:
        calls.append("svm")
        assert config is pipeline_config
        assert project_root == streamlit_app.PROJECT_ROOT
        return selected_model

    monkeypatch.setattr(
        streamlit_app,
        "MODEL_LOADERS",
        {
            "svm": selected_loader,
            "cnn": lambda *_args: pytest.fail("fallback model should not load"),
        },
    )

    loaded = streamlit_app._load_selected_model("svm", pipeline_config)

    assert loaded is selected_model
    assert calls == ["svm"]


def test_load_selected_model_rejects_unknown_key(
    pipeline_config: dict,
) -> None:
    with pytest.raises(ValueError, match="Unknown dashboard model key"):
        streamlit_app._load_selected_model("unknown", pipeline_config)


@pytest.mark.parametrize(
    "changed_file",
    ["config", "artifact", "metadata", "manifest", "manifest_metadata"],
)
def test_artifact_cache_identity_changes_with_bound_file_contents(
    changed_file: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = {
        "config": tmp_path / "pipeline.json",
        "artifact": tmp_path / "pipeline.joblib",
        "metadata": tmp_path / "metadata.json",
        "manifest": tmp_path / "manifest.csv",
        "manifest_metadata": tmp_path / "manifest.json",
    }
    for name, path in paths.items():
        path.write_bytes(f"initial-{name}".encode())

    monkeypatch.setattr(streamlit_app, "CONFIG_PATH", paths["config"])
    monkeypatch.setattr(streamlit_app, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        streamlit_app,
        "resolve_trusted_artifact_paths",
        lambda *_args: ArtifactPaths(
            artifact=paths["artifact"],
            metadata=paths["metadata"],
        ),
    )

    config = {"paths": {"manifest_path": "manifest.csv"}}
    initial_identity = streamlit_app.artifact_cache_identity("svm", config)
    repeated_identity = streamlit_app.artifact_cache_identity("svm", config)
    paths[changed_file].write_bytes(f"changed-{changed_file}".encode())
    changed_identity = streamlit_app.artifact_cache_identity("svm", config)

    assert repeated_identity == initial_identity
    assert changed_identity != initial_identity


def test_artifact_cache_identity_rejects_missing_manifest_dependency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "pipeline.json"
    artifact_path = tmp_path / "pipeline.joblib"
    metadata_path = tmp_path / "metadata.json"
    manifest_path = tmp_path / "manifest.csv"
    manifest_metadata_path = tmp_path / "manifest.json"
    for path in (
        config_path,
        artifact_path,
        metadata_path,
        manifest_path,
        manifest_metadata_path,
    ):
        path.write_bytes(b"present")
    monkeypatch.setattr(streamlit_app, "CONFIG_PATH", config_path)
    monkeypatch.setattr(streamlit_app, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        streamlit_app,
        "resolve_trusted_artifact_paths",
        lambda *_args: ArtifactPaths(artifact_path, metadata_path),
    )
    manifest_metadata_path.unlink()

    with pytest.raises(FileNotFoundError):
        streamlit_app.artifact_cache_identity(
            "svm", {"paths": {"manifest_path": "manifest.csv"}}
        )


@pytest.mark.parametrize(
    ("model_key", "expected_adapter"),
    [("svm", "classical"), ("cnn", "cnn")],
)
def test_predict_selected_model_routes_to_family_adapter(
    model_key: str,
    expected_adapter: str,
    pipeline_config: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_result = InferenceResult(
        model_key=model_key,
        predicted_class="Uninfected",
        predicted_label=0,
        model_score=-0.1 if model_key == "svm" else 0.4,
        score_type="decision_margin" if model_key == "svm" else "sigmoid_probability",
        decision_boundary=0.0 if model_key == "svm" else 0.5,
        calibrated=False,
        elapsed_seconds=0.01,
    )
    calls: list[str] = []

    def classical_adapter(*_args: object) -> InferenceResult:
        calls.append("classical")
        return expected_result

    def cnn_adapter(*_args: object) -> InferenceResult:
        calls.append("cnn")
        return expected_result

    monkeypatch.setattr(streamlit_app, "predict_classical_image", classical_adapter)
    monkeypatch.setattr(streamlit_app, "predict_cnn_image", cnn_adapter)

    actual_result = streamlit_app._predict_selected_model(
        model_key,
        object(),
        Image.new("RGB", (12, 12)),
        pipeline_config,
    )

    assert actual_result is expected_result
    assert calls == [expected_adapter]


def test_validation_metrics_use_development_evidence() -> None:
    classical_recall, classical_f1 = streamlit_app._load_validation_metrics(
        "random_forest"
    )
    cnn_recall, cnn_f1 = streamlit_app._load_validation_metrics("cnn")

    assert classical_recall == pytest.approx(0.9574780058651027)
    assert classical_f1 == pytest.approx(0.9619445126442425)
    assert cnn_recall == pytest.approx(0.9540566959921799)
    assert cnn_f1 == pytest.approx(0.9573320255026974)


def test_cnn_validation_metrics_reject_changed_stability_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "phase6_cnn_stability.json"
    report_path.write_text("{}", encoding="utf-8")
    review_path = tmp_path / "phase6_cnn_stability_review.json"
    review_path.write_text(
        '{"source_evidence":{"path":"phase6_cnn_stability.json",'
        '"sha256":"' + "0" * 64 + '"}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(streamlit_app, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(streamlit_app, "CNN_STABILITY_PATH", report_path)
    monkeypatch.setattr(streamlit_app, "CNN_VALIDATION_PATH", review_path)

    with pytest.raises(ValueError, match="reviewed checksum"):
        streamlit_app._load_validation_metrics("cnn")


@pytest.mark.parametrize(
    ("model_key", "expected_label"),
    [
        ("gaussian_naive_bayes", "Classical feature fingerprint"),
        ("cnn", "CNN transform fingerprint"),
    ],
)
def test_model_input_identity_uses_family_specific_fingerprint(
    model_key: str,
    expected_label: str,
    pipeline_config: dict,
) -> None:
    label, fingerprint = streamlit_app.model_input_identity(
        model_key,
        pipeline_config,
    )

    assert label == expected_label
    assert len(fingerprint) == 64
    bytes.fromhex(fingerprint)


def test_model_input_identity_ignores_dashboard_only_changes(
    pipeline_config: dict,
) -> None:
    changed_config = deepcopy(pipeline_config)
    changed_config["dashboard"]["disclaimer"] = "Different UI wording"

    assert streamlit_app.model_input_identity(
        "cnn",
        changed_config,
    ) == streamlit_app.model_input_identity("cnn", pipeline_config)


def test_model_input_identity_changes_with_relevant_preprocessing(
    pipeline_config: dict,
) -> None:
    changed_config = deepcopy(pipeline_config)
    changed_config["image_preprocessing"]["cnn"]["width"] = 129

    assert streamlit_app.model_input_identity(
        "cnn",
        changed_config,
    ) != streamlit_app.model_input_identity("cnn", pipeline_config)


def test_streamlit_dashboard_smoke_renders_shell_without_loading_artifacts() -> None:
    app = AppTest.from_file(
        str(streamlit_app.PROJECT_ROOT / "app" / "streamlit_app.py")
    ).run(timeout=10)

    assert list(app.exception) == []
    assert [title.value for title in app.title] == ["Malaria Detection System"]
    assert len(app.selectbox) == 1
    assert [warning.value for warning in app.warning] == [
        (
            "For educational and research use only. This prediction is not a "
            "medical diagnosis."
        )
    ]


def test_streamlit_result_rendering_preserves_native_score_and_warning() -> None:
    app = AppTest.from_function(
        _parasitized_result_app,
        default_timeout=10,
    ).run()

    assert list(app.exception) == []
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ("Predicted class", "Parasitized"),
        ("Model score", "0.2000"),
    ]
    assert [warning.value for warning in app.warning] == [
        (
            "The selected model classified this cell as Parasitized. This is an "
            "educational model output, not a clinical diagnosis."
        )
    ]
    assert [expander.label for expander in app.expander] == ["Model details"]
    assert any(
        "Classical feature fingerprint" in markdown.value
        for markdown in app.markdown
    )


def test_streamlit_selected_model_error_explicitly_rejects_fallback() -> None:
    app = AppTest.from_function(
        _selected_model_error_app,
        default_timeout=10,
    ).run()

    assert list(app.exception) == []
    assert [error.value for error in app.error] == [
        (
            "The selected model could not produce a prediction: artifact is "
            "missing. No fallback model was used."
        )
    ]
