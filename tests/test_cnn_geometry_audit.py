import csv
import hashlib
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

import malaria_detection
from malaria_detection.dataset.manifest import (
    fingerprint_manifest,
    fingerprint_split_assignments,
)
from malaria_detection.reporting import cnn_geometry_audit
from malaria_detection.reporting.cnn_geometry_audit import (
    _build_rerun_command,
    _validate_output_path,
    audit_cnn_geometry,
    build_cnn_geometry_audit_report,
)

SHARED_CONFIG = {
    "exif_transpose": True,
    "output_color_mode": "RGB",
    "reject_empty_files": True,
    "minimum_source_width": 2,
    "minimum_source_height": 2,
    "maximum_source_pixels": 100,
}
CNN_CONFIG = {
    "width": 128,
    "height": 128,
    "resize_interpolation": "bilinear",
    "preserve_aspect_ratio": True,
    "padding_mode": "center_square",
    "padding_color": [0, 0, 0],
}


def _image_bytes(width: int, height: int) -> bytes:
    output = BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(
        output,
        format="PNG",
    )
    return output.getvalue()


def _manifest_rows() -> tuple[list[dict[str, object]], dict[str, bytes]]:
    image_bytes_by_path = {
        "train-parasitized.png": _image_bytes(2, 4),
        "train-infected-uninfected.png": _image_bytes(4, 2),
        "train-healthy.png": _image_bytes(2, 2),
        "validation.png": _image_bytes(3, 2),
        "test.png": _image_bytes(2, 3),
    }
    rows: list[dict[str, object]] = [
        {
            "relative_path": "train-parasitized.png",
            "class_name": "Parasitized",
            "label": 1,
            "canonical_patient_id": "P1",
            "sha256": hashlib.sha256(
                image_bytes_by_path["train-parasitized.png"]
            ).hexdigest(),
            "leakage_group_id": "G1",
            "width": 2,
            "height": 4,
            "partition": "train",
        },
        {
            "relative_path": "train-infected-uninfected.png",
            "class_name": "Uninfected",
            "label": 0,
            "canonical_patient_id": "P1",
            "sha256": hashlib.sha256(
                image_bytes_by_path["train-infected-uninfected.png"]
            ).hexdigest(),
            "leakage_group_id": "G1",
            "width": 4,
            "height": 2,
            "partition": "train",
        },
        {
            "relative_path": "train-healthy.png",
            "class_name": "Uninfected",
            "label": 0,
            "canonical_patient_id": "P2",
            "sha256": hashlib.sha256(
                image_bytes_by_path["train-healthy.png"]
            ).hexdigest(),
            "leakage_group_id": "G2",
            "width": 2,
            "height": 2,
            "partition": "train",
        },
        {
            "relative_path": "validation.png",
            "class_name": "Uninfected",
            "label": 0,
            "canonical_patient_id": "P3",
            "sha256": hashlib.sha256(
                image_bytes_by_path["validation.png"]
            ).hexdigest(),
            "leakage_group_id": "G3",
            "width": 3,
            "height": 2,
            "partition": "validation",
        },
        {
            "relative_path": "test.png",
            "class_name": "Parasitized",
            "label": 1,
            "canonical_patient_id": "P4",
            "sha256": hashlib.sha256(image_bytes_by_path["test.png"]).hexdigest(),
            "leakage_group_id": "G4",
            "width": 2,
            "height": 3,
            "partition": "test",
        },
    ]
    manifest_fingerprint = fingerprint_manifest(rows)
    split_fingerprint = fingerprint_split_assignments(
        {Path(str(row["relative_path"])): str(row["partition"]) for row in rows}
    )
    for row in rows:
        row["manifest_fingerprint"] = manifest_fingerprint
        row["split_fingerprint"] = split_fingerprint
    return rows, image_bytes_by_path


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _declared_split_fingerprint(rows: list[dict[str, object]]) -> str:
    return str(rows[0]["split_fingerprint"])


def _declared_manifest_fingerprint(rows: list[dict[str, object]]) -> str:
    return str(rows[0]["manifest_fingerprint"])


def test_audit_cnn_geometry_opens_only_training_images_and_groups_cohorts(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, image_bytes_by_path = _manifest_rows()
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    def training_only_reader(path: Path) -> bytes:
        opened_paths.append(path)
        if not path.name.startswith("train-"):
            raise AssertionError("Audit opened a non-training image")
        return image_bytes_by_path[path.name]

    report = audit_cnn_geometry(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CNN_CONFIG,
        _declared_manifest_fingerprint(rows),
        _declared_split_fingerprint(rows),
        image_reader=training_only_reader,
    )

    assert [path.name for path in opened_paths] == [
        "train-parasitized.png",
        "train-infected-uninfected.png",
        "train-healthy.png",
    ]
    assert report["image_reads_by_partition"] == {
        "test": 0,
        "train": 3,
        "validation": 0,
    }
    assert report["overall"]["images"] == 3  # type: ignore[index]
    assert report["overall"]["patients"] == 2  # type: ignore[index]
    assert report["by_patient_cohort"]["infected_patient"]["images"] == 2  # type: ignore[index]
    assert report["by_patient_cohort"]["healthy_control"]["images"] == 1  # type: ignore[index]
    assert report["by_class"]["Parasitized"][  # type: ignore[index]
        "cnn_geometric_padding_fraction"
    ]["mean"] == pytest.approx(0.5)
    assert report["by_class"]["Uninfected"][  # type: ignore[index]
        "cnn_geometric_padding_fraction"
    ]["mean"] == pytest.approx(0.25)
    assert report["training_image_sha256_verified"] is True
    assert report["training_image_dimensions_verified"] is True
    assert report["class_names_authenticated_by_label"] is True


def test_audit_cnn_geometry_records_stable_opened_path_fingerprint(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, image_bytes_by_path = _manifest_rows()
    _write_manifest(manifest_path, rows)

    def image_reader(path: Path) -> bytes:
        return image_bytes_by_path[path.name]

    first_report = audit_cnn_geometry(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CNN_CONFIG,
        _declared_manifest_fingerprint(rows),
        _declared_split_fingerprint(rows),
        image_reader=image_reader,
    )
    second_report = audit_cnn_geometry(
        manifest_path,
        tmp_path,
        SHARED_CONFIG,
        CNN_CONFIG,
        _declared_manifest_fingerprint(rows),
        _declared_split_fingerprint(rows),
        image_reader=image_reader,
    )

    assert (
        first_report["opened_relative_paths_sha256"]
        == second_report["opened_relative_paths_sha256"]
    )


def test_audit_rejects_tampered_split_before_opening_any_image(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, _ = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[3]["partition"] = "train"
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="assignments.*split fingerprint"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or b"",
        )

    assert opened_paths == []


def test_audit_rejects_tampered_identity_before_opening_any_image(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, _ = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[0]["sha256"] = "0" * 64
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="identity.*manifest fingerprint"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or b"",
        )

    assert opened_paths == []


def test_audit_rejects_internally_consistent_alternate_split_before_image_read(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, _ = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[3]["partition"] = "train"
    alternate_split_fingerprint = fingerprint_split_assignments(
        {Path(str(row["relative_path"])): str(row["partition"]) for row in rows}
    )
    for row in rows:
        row["split_fingerprint"] = alternate_split_fingerprint
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="trusted expected fingerprint"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or b"",
        )

    assert opened_paths == []


def test_audit_rejects_internally_consistent_alternate_manifest_before_image_read(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, _ = _manifest_rows()
    expected_manifest_fingerprint = _declared_manifest_fingerprint(rows)
    expected_split_fingerprint = _declared_split_fingerprint(rows)
    rows[0].update(
        {
            "label": 0,
            "class_name": "Uninfected",
            "canonical_patient_id": "alternate-patient",
            "sha256": "0" * 64,
            "leakage_group_id": "alternate-group",
        }
    )
    alternate_manifest_fingerprint = fingerprint_manifest(rows)
    for row in rows:
        row["manifest_fingerprint"] = alternate_manifest_fingerprint
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="identity.*trusted expected fingerprint"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            expected_manifest_fingerprint,
            expected_split_fingerprint,
            image_reader=lambda path: opened_paths.append(path) or b"",
        )

    assert opened_paths == []


def test_audit_rejects_class_name_that_disagrees_with_authenticated_label(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, _ = _manifest_rows()
    rows[0]["class_name"] = "Uninfected"
    _write_manifest(manifest_path, rows)
    opened_paths: list[Path] = []

    with pytest.raises(ValueError, match="class name.*authenticated label"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            _declared_manifest_fingerprint(rows),
            _declared_split_fingerprint(rows),
            image_reader=lambda path: opened_paths.append(path) or b"",
        )

    assert opened_paths == []


def test_audit_rejects_changed_training_bytes_before_aggregation(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, image_bytes_by_path = _manifest_rows()
    _write_manifest(manifest_path, rows)

    def changed_reader(path: Path) -> bytes:
        if path.name == "train-parasitized.png":
            return _image_bytes(3, 3)
        return image_bytes_by_path[path.name]

    with pytest.raises(ValueError, match="checksum does not match manifest"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            _declared_manifest_fingerprint(rows),
            _declared_split_fingerprint(rows),
            image_reader=changed_reader,
        )


def test_audit_rejects_dimensions_that_disagree_with_decoded_image(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    rows, image_bytes_by_path = _manifest_rows()
    rows[0]["width"] = 3
    _write_manifest(manifest_path, rows)

    with pytest.raises(ValueError, match="dimensions do not match manifest"):
        audit_cnn_geometry(
            manifest_path,
            tmp_path,
            SHARED_CONFIG,
            CNN_CONFIG,
            _declared_manifest_fingerprint(rows),
            _declared_split_fingerprint(rows),
            image_reader=lambda path: image_bytes_by_path[path.name],
        )


@pytest.mark.parametrize(
    "protected_input_name",
    ["configuration", "manifest", "audit_driver", "preprocessing_source"],
)
def test_output_path_must_not_alias_static_audit_input(
    tmp_path: Path,
    protected_input_name: str,
) -> None:
    config_path = tmp_path / "custom-config.json"
    config_path.write_text("{}\n", encoding="utf-8")
    manifest_path = tmp_path / "custom-manifest.csv"
    manifest_path.write_text("relative_path\n", encoding="utf-8")
    driver_path = Path(cnn_geometry_audit.__file__).resolve()
    preprocessing_path = Path(malaria_detection.__file__).resolve().with_name("preprocessing.py")
    protected_paths = {
        "configuration": config_path,
        "manifest": manifest_path,
        "audit_driver": driver_path,
        "preprocessing_source": preprocessing_path,
    }
    output_path = protected_paths[protected_input_name]
    original_bytes = output_path.read_bytes()

    with pytest.raises(ValueError, match="output path must be distinct"):
        _validate_output_path(
            tmp_path,
            config_path,
            manifest_path,
            output_path,
        )

    assert output_path.read_bytes() == original_bytes


def test_output_path_must_not_alias_manifest_image_through_normalized_path(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "custom-config.json"
    config_path.write_text("{}\n", encoding="utf-8")
    image_path = tmp_path / "image.png"
    image_path.write_bytes(_image_bytes(2, 2))
    manifest_path = tmp_path / "custom-manifest.csv"
    manifest_path.write_text("relative_path\nimage.png\n", encoding="utf-8")
    aliased_output_path = tmp_path / "nested" / ".." / "image.png"

    with pytest.raises(ValueError, match="manifest image path"):
        _validate_output_path(
            tmp_path,
            config_path,
            manifest_path,
            aliased_output_path,
        )

    assert image_path.read_bytes() == _image_bytes(2, 2)


def test_output_path_must_not_alias_manifest_image_through_filesystem_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "custom-config.json"
    config_path.write_text("{}\n", encoding="utf-8")
    image_path = tmp_path / "image.png"
    image_path.write_bytes(_image_bytes(2, 2))
    output_path = tmp_path / "report.json"
    output_path.write_text("existing report\n", encoding="utf-8")
    manifest_path = tmp_path / "custom-manifest.csv"
    manifest_path.write_text("relative_path\nimage.png\n", encoding="utf-8")
    original_filesystem_identity = cnn_geometry_audit._filesystem_identity

    def filesystem_identity_with_alias(path: Path) -> tuple[int, int] | None:
        if path.resolve() in {image_path.resolve(), output_path.resolve()}:
            return 1, 2
        return original_filesystem_identity(path)

    monkeypatch.setattr(
        cnn_geometry_audit,
        "_filesystem_identity",
        filesystem_identity_with_alias,
    )

    with pytest.raises(ValueError, match="manifest image path"):
        _validate_output_path(
            tmp_path,
            config_path,
            manifest_path,
            output_path,
        )

    assert output_path.read_text(encoding="utf-8") == "existing report\n"


def test_build_report_rejects_image_output_before_loading_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "custom-config.json"
    config_path.write_text("{}\n", encoding="utf-8")
    image_path = tmp_path / "image.png"
    image_path.write_bytes(_image_bytes(2, 2))
    manifest_path = tmp_path / "custom-manifest.csv"
    manifest_path.write_text("relative_path\nimage.png\n", encoding="utf-8")
    monkeypatch.setattr(
        cnn_geometry_audit,
        "load_config",
        lambda _path: pytest.fail("Configuration loaded before path validation"),
    )

    with pytest.raises(ValueError, match="manifest image path"):
        build_cnn_geometry_audit_report(
            tmp_path,
            config_path,
            manifest_path,
            image_path,
            "audit-revision",
            "preprocessing-revision",
            "manifest-fingerprint",
            "split-fingerprint",
        )


def test_build_report_records_rerun_command_from_actual_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_root = Path(malaria_detection.__file__).resolve().parents[2]
    config_path = tmp_path / "custom config.json"
    config_path.write_text("{}\n", encoding="utf-8")
    manifest_path = tmp_path / "custom manifest.csv"
    manifest_path.write_text("relative_path\n", encoding="utf-8")
    output_path = tmp_path / "custom report.json"
    monkeypatch.setattr(
        cnn_geometry_audit,
        "load_config",
        lambda _path: {
            "image_preprocessing": {
                "shared": {},
                "cnn": {},
            }
        },
    )
    monkeypatch.setattr(
        cnn_geometry_audit,
        "audit_cnn_geometry",
        lambda *_args, **_kwargs: {},
    )

    report = build_cnn_geometry_audit_report(
        project_root,
        config_path,
        manifest_path,
        output_path,
        "working tree's revision",
        "preprocessing-revision",
        "manifest-fingerprint",
        "split-fingerprint",
    )

    command = report["provenance"]["command"]  # type: ignore[index]
    assert command == _build_rerun_command(
        project_root,
        config_path,
        manifest_path,
        output_path,
        "working tree's revision",
        "preprocessing-revision",
        "manifest-fingerprint",
        "split-fingerprint",
    )
    assert f"--project-root '{project_root.resolve()}'" in command
    assert f"--config '{config_path.resolve()}'" in command
    assert f"--manifest '{manifest_path.resolve()}'" in command
    assert f"--output '{output_path.resolve()}'" in command
    assert "--source-revision 'working tree''s revision'" in command
    assert "configs/pipeline.json" not in command
