import json
import uuid
from pathlib import Path, PurePosixPath

import pytest

from malaria_detection.config import (
    load_config,
    validate_config,
    validate_split_fractions,
)


# ====================================
# GENERAL / VERSION
# ====================================
@pytest.fixture
def valid_config() -> dict:
    return load_config(Path("configs/pipeline.json"))


def test_load_config_returns_supported_config_version(valid_config: dict) -> None:
    assert valid_config["config_version"] == 2, "config_version must be 2"


@pytest.mark.parametrize(
    ("invalid_value", "error_match"),
    [
        (None, "integer"),
        (True, "integer"),
        ("1", "integer"),
        (1, "version"),
    ],
)
def test_validate_config_rejects_invalid_config_version(
    invalid_value: object,
    error_match: str,
    valid_config: dict,
) -> None:
    valid_config["config_version"] = invalid_value

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


# ====================================
# PROJECT
# ====================================
@pytest.mark.parametrize(
    "setting_name",
    [
        "name",
        "environment",
        "python_version"
    ],
)
@pytest.mark.parametrize(
    "invalid_string_value",
    ["", None, True, 1, [], (), {}],
)
def test_validate_config_rejects_empty_or_non_string_project_settings(
    setting_name: str,
    invalid_string_value: object,
    valid_config: dict,
) -> None:
    valid_config["project"][setting_name] = invalid_string_value

    with pytest.raises(ValueError, match="string"):
        validate_config(valid_config)


def test_validate_config_requires_local_project_environment(valid_config: dict) -> None:
    valid_config["project"]["environment"] = "cloud"

    with pytest.raises(ValueError, match="local"):
        validate_config(valid_config)


def test_validate_config_requires_python_version_3_11(valid_config: dict) -> None:
    valid_config["project"]["python_version"] = "3.16"

    with pytest.raises(ValueError, match="3.11"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "non_integer",
    [None, True, "42", (), [], {}],
)
def test_validate_config_requires_integer_project_random_seed(
    non_integer: object,
    valid_config: dict,
) -> None:
    valid_config["project"]["random_seed"] = non_integer

    with pytest.raises(ValueError, match="integer"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "non_boolean",
    ["True", None, 1, [], (), {}],
)
def test_validate_config_rejects_non_boolean_educational_use_only(
    non_boolean: object,
    valid_config: dict
) -> None:
    valid_config["project"]["educational_use_only"] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


def test_validate_config_requires_educational_use_only_enabled(
    valid_config: dict,
) -> None:
    valid_config["project"]["educational_use_only"] = False

    with pytest.raises(ValueError, match="true"):
        validate_config(valid_config)


# ====================================
# PATHS
# ====================================
@pytest.mark.parametrize(
    "setting_name",
    [
        "raw_images_dir",
        "manifest_path",
        "fold_assignments_path",
        "fold_metadata_path",
        "feature_cache_path",
        "feature_metadata_path",
        "classical_search_results_path",
        "models_dir",
        "reports_dir",
        "figures_dir",
    ],
)
@pytest.mark.parametrize(
    "empty_or_non_string",
    ["", None, True, 1, [], (), {}],
)
def test_validate_config_rejects_empty_or_non_string_paths(
    setting_name: str,
    empty_or_non_string: object,
    valid_config: dict,
) -> None:
    valid_config["paths"][setting_name] = empty_or_non_string

    with pytest.raises(ValueError, match="string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "absolute_path",
    [
        "/data/raw/cell_images",
        "C:/data/raw/cell_images",
        r"\\server\share\cell_images",
    ],
)
def test_validate_config_rejects_absolute_paths(
    absolute_path: str,
    valid_config: dict,
) -> None:
    valid_config["paths"]["raw_images_dir"] = absolute_path

    with pytest.raises(ValueError, match="repository-relative"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    [
        "raw_images_dir",
        "manifest_path",
        "fold_assignments_path",
        "fold_metadata_path",
        "feature_cache_path",
        "feature_metadata_path",
        "classical_search_results_path",
        "models_dir",
        "reports_dir",
        "figures_dir",
    ],
)
@pytest.mark.parametrize(
    "invalid_path",
    [
        "../images",
        "data/raw/../processed",
        r"data\raw\..\processed",
    ],
)
def test_validate_config_rejects_paths_with_parent_directory_traversal(
    setting_name: str,
    invalid_path: str,
    valid_config: dict,
) -> None:
    valid_config["paths"][setting_name] = invalid_path

    with pytest.raises(ValueError, match="parent"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    [
        "manifest_path",
        "fold_assignments_path",
        "fold_metadata_path",
        "feature_cache_path",
        "feature_metadata_path",
        "classical_search_results_path",
    ],
)
def test_validate_config_rejects_invalid_path_suffixes(
    setting_name: str,
    valid_config: dict,
) -> None:
    current_path = PurePosixPath(valid_config["paths"][setting_name])
    valid_config["paths"][setting_name] = str(current_path.with_suffix(".pdf"))

    with pytest.raises(ValueError, match="suffix"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "sub_path",
    [
        "data/raw",
        "data/raw/subfolder",
        "data/raw/deep/nested/path/file.csv",
    ],
)
@pytest.mark.parametrize(
    "setting_name",
    [
        "manifest_path",
        "fold_assignments_path",
        "fold_metadata_path",
        "feature_cache_path",
        "feature_metadata_path",
        "classical_search_results_path",
        "models_dir",
        "reports_dir",
        "figures_dir",
    ],
)
def test_validate_config_rejects_generated_output_paths_under_raw_data(
    setting_name: str,
    sub_path: str,
    valid_config: dict,
) -> None:
    valid_config["paths"][setting_name] = sub_path

    with pytest.raises(ValueError, match="raw"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    [
        "manifest_path",
        "fold_assignments_path",
        "fold_metadata_path",
        "feature_cache_path",
        "feature_metadata_path",
        "classical_search_results_path",
        "models_dir",
        "reports_dir",
        "figures_dir",
    ],
)
def test_validate_config_allows_nonexistent_configured_paths(
    setting_name: str,
    valid_config: dict,
) -> None:
    unique_dir = f"nonexistent_{uuid.uuid4().hex}"
    current_path = valid_config["paths"][setting_name]
    nonexistent_target = Path(unique_dir) / current_path

    valid_config["paths"][setting_name] = str(nonexistent_target)

    assert not nonexistent_target.exists()

    validate_config(valid_config)


# ====================================
# DATA / INTEGRITY / SPLIT
# ====================================
# +++++ DATA +++++
def test_validate_config_rejects_incorrect_class_mapping(valid_config: dict) -> None:
    valid_config["data"]["class_mapping"]["Parasitized"] = 0

    with pytest.raises(ValueError, match="mapping"):
        validate_config(valid_config)


def test_validate_config_rejects_boolean_class_mapping_label(
    valid_config: dict,
) -> None:
    valid_config["data"]["class_mapping"]["Parasitized"] = True

    with pytest.raises(ValueError, match="mapping"):
        validate_config(valid_config)


def test_validate_config_rejects_incorrect_positive_class(valid_config: dict) -> None:
    valid_config["data"]["positive_class"] = "Uninfected"

    with pytest.raises(ValueError, match="positive configuration"):
        validate_config(valid_config)


def test_validate_config_rejects_incorrect_positive_label(valid_config: dict) -> None:
    valid_config["data"]["positive_label"] = 0

    with pytest.raises(ValueError, match="positive configuration"):
        validate_config(valid_config)


def test_validate_config_rejects_boolean_positive_label(valid_config: dict) -> None:
    valid_config["data"]["positive_label"] = True

    with pytest.raises(ValueError, match="positive configuration"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "image_count",
    [
        "expected_total_images",
        "expected_images_per_class",
    ],
)
@pytest.mark.parametrize(
    "non_positive_integer",
    [
        0,
        None,
        True,
        "9",
    ],
)
def test_validate_config_rejects_non_positive_integer_expected_image_counts(
    image_count: str,
    non_positive_integer: object,
    valid_config: dict,
) -> None:
    valid_config["data"][image_count] = non_positive_integer

    with pytest.raises(ValueError, match="integer"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "count",
    [
        1,
        27000,  # Under total
        28000,  # Over total
    ],
)
def test_validate_config_rejects_inconsistent_expected_image_counts(
    count: int,
    valid_config: dict,
) -> None:
    valid_config["data"]["expected_total_images"] = count

    with pytest.raises(ValueError, match="equal to per-class count"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "extension",
    [
        ".png",
        ".jpg",
        ".jpeg",
    ],
)
def test_validate_config_rejects_duplicate_supported_extensions(
    extension: str,
    valid_config: dict,
) -> None:
    valid_config["data"]["supported_extensions"].append(extension)

    with pytest.raises(ValueError, match="duplicate"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "extension",
    [
        ".png",
        ".jpg",
        ".jpeg",
    ],
)
def test_validate_config_rejects_incomplete_supported_extensions(
    extension: str,
    valid_config: dict,
) -> None:
    valid_config["data"]["supported_extensions"].remove(extension)

    with pytest.raises(ValueError, match="incomplete"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "unhashable_type",
    [
        [1, 2, 3],
        {"a": "b"},
    ],
)
def test_validate_config_rejects_non_string_supported_extensions(
    unhashable_type: object,
    valid_config: dict,
) -> None:
    valid_config["data"]["supported_extensions"].remove(".jpg")
    valid_config["data"]["supported_extensions"].append(unhashable_type)

    with pytest.raises(ValueError, match="string"):
        validate_config(valid_config)


# +++++ INTEGRITY +++++
@pytest.mark.parametrize(
    "non_boolean",
    ["True", None, 1, [], (), {}],
)
@pytest.mark.parametrize(
    "integrity_check",
    [
        "verify_decoding",
        "record_dimensions",
        "record_color_mode",
        "detect_exact_duplicates"
    ],
)
def test_validate_config_rejects_non_boolean_integrity_checks(
    non_boolean: object,
    integrity_check: str,
    valid_config: dict,
) -> None:
    valid_config["data"]["integrity_checks"][integrity_check] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "integrity_check",
    [
        "verify_decoding",
        "record_dimensions",
        "record_color_mode",
        "detect_exact_duplicates"
    ]
)
def test_validate_config_requires_integrity_checks_enabled(
    integrity_check: str,
    valid_config: dict,
) -> None:
    valid_config["data"]["integrity_checks"][integrity_check] = False

    with pytest.raises(ValueError, match="true"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["md5", "", None, True, 1, [], {}],
)
def test_validate_config_requires_sha256_checksum_algorithm(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["data"]["integrity_checks"]["checksum_algorithm"] = invalid_value

    with pytest.raises(ValueError, match="sha256|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["skip", "", None, True, 1, [], {}],
)
def test_validate_config_requires_corrupt_file_handling_to_exclude_and_report(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["data"]["integrity_checks"]["corrupt_file_action"] = invalid_value

    with pytest.raises(ValueError, match="exclude_and_report|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["skip", "", None, True, 1, [], {}],
)
def test_validate_config_requires_unexpected_class_handling_to_fail(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["data"]["integrity_checks"]["unexpected_class_action"] = invalid_value

    with pytest.raises(ValueError, match="fail|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["random_holdout", "", None, True, 1, [], {}],
)
def test_validate_config_requires_grouped_stratified_holdout_strategy(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["data"]["split"]["strategy"] = invalid_value

    with pytest.raises(ValueError, match="grouped_stratified_holdout|string"):
        validate_config(valid_config)


# +++++ SPLIT +++++
def test_validate_split_fractions_rejects_incorrect_total() -> None:
    with pytest.raises(ValueError, match="total"):
        validate_split_fractions(
            0.5,
            0.1,
            0.2,
        )


def test_validate_split_fractions_accepts_total_of_one() -> None:
    validate_split_fractions(
        0.8,
        0.1,
        0.1,
    )


def test_validate_split_fractions_rejects_negative_fraction() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate_split_fractions(
            -0.1,
            0.5,
            0.6,
        )


def test_validate_split_fractions_rejects_none_fraction() -> None:
    with pytest.raises(ValueError, match="number"):
        validate_split_fractions(
            None,
            0.7,
            0.3,
        )


@pytest.mark.parametrize(
    "non_boolean",
    ["True", None, 1, [], (), {}],
)
def test_validate_config_rejects_non_boolean_shuffle_setting(
    non_boolean: object,
    valid_config: dict,
) -> None:
    valid_config["data"]["split"]["shuffle"] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


def test_validate_config_allows_shuffle_disabled(valid_config: dict) -> None:
    valid_config["data"]["split"]["shuffle"] = False

    validate_config(valid_config)


@pytest.mark.parametrize(
    "non_integer_value",
    [
        None,
        True,
        "42",
    ],
)
def test_validate_config_rejects_non_integer_split_seed(
    non_integer_value: object,
    valid_config: dict,
) -> None:
    valid_config["data"]["split"]["random_seed"] = non_integer_value

    with pytest.raises(ValueError, match="integer"):
        validate_config(valid_config)


def test_validate_config_requires_split_seed_to_match_project_seed(
    valid_config: dict,
) -> None:
    valid_config["data"]["split"]["random_seed"] = (
        valid_config["project"]["random_seed"] + 5
    )

    with pytest.raises(ValueError, match="match"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_group_key",
    ["sha256", "patient_id", "", None, True, 1, [], {}],
)
def test_validate_config_requires_canonical_patient_holdout_group_key(
    invalid_group_key: object,
    valid_config: dict,
) -> None:
    valid_config["data"]["split"]["group_key"] = invalid_group_key

    with pytest.raises(ValueError, match="canonical_patient_id|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_duplicate_group_key",
    ["canonical_patient_id", "md5", "", None, True, 1, [], {}],
)
def test_validate_config_requires_sha256_duplicate_group_key(
    invalid_duplicate_group_key: object,
    valid_config: dict,
) -> None:
    valid_config["data"]["split"][
        "duplicate_group_key"
    ] = invalid_duplicate_group_key

    with pytest.raises(ValueError, match="sha256|string"):
        validate_config(valid_config)


def test_validate_config_requires_duplicate_group_key(valid_config: dict) -> None:
    del valid_config["data"]["split"]["duplicate_group_key"]

    with pytest.raises(ValueError, match="duplicate_group_key"):
        validate_config(valid_config)


# ====================================
# IMAGE
# ====================================
def test_pipeline_configuration_separates_preprocessing_by_model_family() -> None:
    config = json.loads(Path("configs/pipeline.json").read_text(encoding="utf-8"))

    assert set(config["image_preprocessing"]) == {
        "shared",
        "classical",
        "cnn",
    }


@pytest.mark.parametrize(
    "required_contract",
    ["shared", "classical", "cnn"],
)
def test_validate_config_requires_every_preprocessing_contract(
    required_contract: str,
    valid_config: dict,
) -> None:
    del valid_config["image_preprocessing"][required_contract]

    with pytest.raises(ValueError, match=required_contract):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "image_setting",
    [
        "minimum_source_width",
        "minimum_source_height",
        "maximum_source_pixels",
    ],
)
@pytest.mark.parametrize(
    "non_positive_integer_value",
    [
        0,
        None,
        True,
        "64",
    ],
)
def test_validate_config_rejects_non_positive_integer_image_settings(
    image_setting: str,
    non_positive_integer_value: object,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"]["shared"][image_setting] = (
        non_positive_integer_value
    )

    with pytest.raises(ValueError, match="integer"):
        validate_config(valid_config)


@pytest.mark.parametrize("family", ["classical", "cnn"])
@pytest.mark.parametrize("dimension", ["width", "height"])
@pytest.mark.parametrize("invalid_value", [0, None, True, "64"])
def test_validate_config_rejects_non_positive_spatial_image_settings(
    family: str,
    dimension: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"][family][dimension] = invalid_value

    with pytest.raises(ValueError, match="integer"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    [
        "exif_transpose",
        "reject_empty_files",
    ],
)
@pytest.mark.parametrize(
    "non_boolean",
    ["True", None, 1, [], (), {}],
)
def test_validate_config_rejects_non_boolean_image_preprocessing_settings(
    setting_name: str,
    non_boolean: object,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"]["shared"][setting_name] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


@pytest.mark.parametrize("family", ["classical", "cnn"])
@pytest.mark.parametrize("non_boolean", ["True", None, 1, [], (), {}])
def test_validate_config_rejects_non_boolean_aspect_ratio_settings(
    family: str,
    non_boolean: object,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"][family]["preserve_aspect_ratio"] = (
        non_boolean
    )

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


@pytest.mark.parametrize("family", ["classical", "cnn"])
def test_validate_config_rejects_cross_wired_aspect_ratio_contracts(
    family: str,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"][family]["preserve_aspect_ratio"] = (
        False
    )

    with pytest.raises(ValueError, match="preserve aspect ratio"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["BGR", "", None, True, 1, [], {}],
)
def test_validate_config_requires_rgb_output_color_mode(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"]["shared"]["output_color_mode"] = (
        invalid_value
    )

    with pytest.raises(ValueError, match="RGB|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["linear", "", None, True, 1, [], {}],
)
@pytest.mark.parametrize("family", ["classical", "cnn"])
def test_validate_config_requires_bilinear_resize_interpolation(
    family: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"][family]["resize_interpolation"] = (
        invalid_value
    )

    with pytest.raises(ValueError, match="bilinear|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "input_set",
    [                                           # max > width * height
        ("maximum_source_pixels", 99),          # 99 < 100
        ("minimum_source_height", 25000000),    # 25,000,000 < 250,000,000
    ],
)
def test_validate_config_requires_max_pixel_count_at_least_minimum_image_area(
    input_set: tuple,
    valid_config: dict
) -> None:
    setting_name, value = input_set
    valid_config["image_preprocessing"]["shared"][setting_name] = value

    with pytest.raises(ValueError, match="greater"):
        validate_config(valid_config)


def test_validate_config_accepts_max_pixel_count_equal_to_minimum_area(
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"]["shared"]["maximum_source_pixels"] = 100

    validate_config(valid_config)


@pytest.mark.parametrize(
    ("family", "invalid_size"),
    [
        ("classical", 32),
        ("classical", 128),
        ("cnn", 64),
        ("cnn", 256),
    ],
)
@pytest.mark.parametrize("dimension", ["height", "width"])
def test_validate_config_requires_model_family_image_dimensions(
    family: str,
    dimension: str,
    invalid_size: int,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"][family][dimension] = invalid_size

    with pytest.raises(ValueError, match="equal to"):
        validate_config(valid_config)


@pytest.mark.parametrize("family", ["classical", "cnn"])
@pytest.mark.parametrize(
    "invalid_value",
    ["square", "", None, True, 1, [], {}],
)
def test_validate_config_requires_center_square_padding(
    family: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"][family]["padding_mode"] = invalid_value

    with pytest.raises(ValueError, match="center_square|string"):
        validate_config(valid_config)


@pytest.mark.parametrize("family", ["classical", "cnn"])
@pytest.mark.parametrize(
    "invalid_value",
    [None, [0, 0], [0, 0, 0.0], [255, 0, 0]],
)
def test_validate_config_requires_black_rgb_padding(
    family: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"][family]["padding_color"] = invalid_value

    with pytest.raises(ValueError, match="list|three RGB|integer|black RGB"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        {},
        {"efficientnet_b0": "unapproved", "resnet50": "unapproved"},
    ],
)
def test_validate_config_requires_approved_torchvision_weight_identifiers(
    invalid_value: object,
    valid_config: dict,
) -> None:
    normalization = valid_config["image_preprocessing"]["cnn"]["normalization"]
    normalization["weight_identifier_by_backbone"] = invalid_value

    with pytest.raises(ValueError, match="dictionary|official Torchvision"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["manual", "", None, True, 1, [], {}],
)
def test_validate_config_requires_weight_derived_cnn_normalization(
    invalid_value: object,
    valid_config: dict,
) -> None:
    normalization = valid_config["image_preprocessing"]["cnn"]["normalization"]
    normalization["source"] = invalid_value

    with pytest.raises(
        ValueError,
        match="torchvision_weight_normalization|string",
    ):
        validate_config(valid_config)


def test_pipeline_config_locks_training_only_cnn_augmentation(
    valid_config: dict,
) -> None:
    assert valid_config["image_preprocessing"]["cnn"]["augmentation"] == {
        "enabled": True,
        "scope": "training_partition_only",
        "horizontal_flip_probability": 0.5,
        "vertical_flip_probability": 0.5,
        "rotation_degrees": [0, 90, 180, 270],
    }


@pytest.mark.parametrize(
    ("setting_name", "invalid_value"),
    [
        ("enabled", False),
        ("scope", "all_partitions"),
        ("horizontal_flip_probability", 1.0),
        ("vertical_flip_probability", 1.0),
        ("rotation_degrees", [0, 45, 90]),
    ],
)
def test_validate_config_rejects_changed_cnn_augmentation_protocol(
    setting_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["image_preprocessing"]["cnn"]["augmentation"][
        setting_name
    ] = invalid_value

    with pytest.raises(ValueError, match="CNN augmentation"):
        validate_config(valid_config)


# ====================================
# FEATURES - HOG, LBP, HSV, CACHE
# ====================================
@pytest.mark.parametrize(
    ("invalid_value", "error_match"),
    [
        (None, "integer"),
        (True, "integer"),
        ("1", "integer"),
        (999, "Feature schema"),
    ],
)
def test_validate_config_rejects_invalid_feature_schema_version(
    invalid_value: object,
    error_match: str,
    valid_config: dict,
) -> None:
    valid_config["features"]["schema_version"] = invalid_value

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


def test_validate_config_requires_expected_feature_order(valid_config: dict) -> None:
    valid_config["features"]["order"] = [
        "hog",
        "hsv_histogram",
        "lbp_histogram",
    ]

    with pytest.raises(ValueError, match="feature order"):
        validate_config(valid_config)


def test_pipeline_config_declares_locked_classical_feature_dimensions(
    valid_config: dict,
) -> None:
    features_config = valid_config["features"]

    assert features_config["hog"]["output_values"] == 1764
    assert features_config["lbp_histogram"]["output_values"] == 26
    assert features_config["hsv_histogram"]["output_values"] == 48
    assert features_config["total_values"] == 1838


@pytest.mark.parametrize(
    ("config_path", "invalid_value", "error_match"),
    [
        (("features", "hog", "output_values"), 1763, "HOG output values"),
        (("features", "lbp_histogram", "output_values"), 25, "LBP output values"),
        (("features", "hsv_histogram", "output_values"), 47, "HSV output values"),
        (("features", "total_values"), 1837, "Total feature values"),
    ],
)
def test_validate_config_requires_locked_classical_feature_dimensions(
    config_path: tuple[str, ...],
    invalid_value: int,
    error_match: str,
    valid_config: dict,
) -> None:
    config_object = valid_config
    for key in config_path[:-1]:
        config_object = config_object[key]
    config_object[config_path[-1]] = invalid_value

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("config_path", "invalid_value", "error_match"),
    [
        (("features", "hog", "orientations"), 8, "HOG orientations"),
        (("features", "hog", "pixels_per_cell"), [16, 16], "HOG pixels per cell"),
        (("features", "hog", "cells_per_block"), [1, 1], "HOG cells per block"),
        (("features", "hog", "transform_sqrt"), False, "HOG transform sqrt"),
        (("features", "lbp_histogram", "radius"), 2, "LBP histogram radius"),
        (("features", "hsv_histogram", "bins_per_channel"), [8, 24, 16], "HSV bins"),
    ],
)
def test_validate_config_requires_locked_classical_feature_settings(
    config_path: tuple[str, ...],
    invalid_value: object,
    error_match: str,
    valid_config: dict,
) -> None:
    config_object = valid_config
    for key in config_path[:-1]:
        config_object = config_object[key]
    config_object[config_path[-1]] = invalid_value

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


def test_validate_config_requires_locked_lbp_points_and_bins(
    valid_config: dict,
) -> None:
    valid_config["features"]["lbp_histogram"]["points"] = 8
    valid_config["features"]["lbp_histogram"]["histogram_bins"] = 10

    with pytest.raises(ValueError, match="LBP histogram points"):
        validate_config(valid_config)


def test_pipeline_config_excludes_black_background_from_histograms(
    valid_config: dict,
) -> None:
    assert valid_config["features"]["lbp_histogram"][
        "exclude_black_background"
    ] is True
    assert valid_config["features"]["hsv_histogram"][
        "exclude_black_background"
    ] is True


@pytest.mark.parametrize("feature_name", ["lbp_histogram", "hsv_histogram"])
def test_validate_config_requires_black_background_exclusion(
    feature_name: str,
    valid_config: dict,
) -> None:
    valid_config["features"][feature_name]["exclude_black_background"] = False

    with pytest.raises(ValueError, match="Exclude black background"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "feature_name",
    [
        "hog",
        "lbp_histogram",
        "hsv_histogram",
    ],
)
def test_validate_config_requires_feature_extractors_enabled(
    feature_name: str,
    valid_config: dict,
) -> None:
    valid_config["features"][feature_name]["enabled"] = False

    with pytest.raises(
        ValueError,
        match=rf"{feature_name} is not enabled",
    ):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "non_boolean",
    ["True", None, 1, [], (), {}],
)
def test_validate_config_rejects_non_boolean_finite_value_validation_setting(
    non_boolean: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["validate_finite_values"] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


def test_validate_config_requires_finite_value_validation_enabled(
    valid_config: dict,
) -> None:
    valid_config["features"]["validate_finite_values"] = False

    with pytest.raises(ValueError, match="true"):
        validate_config(valid_config)


# +++++ HOG +++++
@pytest.mark.parametrize(
    "invalid_value",
    ["default", "", None, True, 1, [], (), {}],
)
def test_validate_config_requires_grayscale_hog_color_input(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"]["color_input"] = invalid_value

    with pytest.raises(ValueError, match="grayscale|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_orientation",
    [
        None,
        True,
        "9",
        0,
    ],
)
def test_validate_config_rejects_invalid_hog_orientations(
    invalid_orientation: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"]["orientations"] = invalid_orientation

    with pytest.raises(ValueError, match="orientation"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "non_integer_value",
    [
        None,
        True,
        "8",
    ],
)
@pytest.mark.parametrize(
    "setting_name",
    [
        "pixels_per_cell",
        "cells_per_block",
    ],
)
def test_validate_config_requires_integer_hog_geometry_values(
    non_integer_value: object,
    setting_name: str,
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"][setting_name] = [8, non_integer_value]

    with pytest.raises(ValueError, match="integer"):
        validate_config(valid_config)

@pytest.mark.parametrize(
    "setting_name",
    [
        "pixels_per_cell",
        "cells_per_block",
    ],
)
def test_validate_config_requires_hog_geometry_pairs(
    setting_name: str,
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"][setting_name] = [8]

    with pytest.raises(ValueError, match="pair"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    [
        "pixels_per_cell",
        "cells_per_block",
    ],
)
def test_validate_config_rejects_non_positive_hog_geometry_values(
    setting_name: str,
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"][setting_name] = [8, 0]

    with pytest.raises(ValueError, match="positive"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    [
        "transform_sqrt",
        "feature_vector",
    ],
)
@pytest.mark.parametrize(
    "non_boolean",
    ["True", None, 1, [], (), {}],
)
def test_validate_config_rejects_non_boolean_hog_settings(
    setting_name: str,
    non_boolean: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"][setting_name] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


def test_validate_config_requires_hog_transform_sqrt_enabled(
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"]["transform_sqrt"] = False

    with pytest.raises(ValueError, match="HOG transform sqrt"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    [
        "pixels_per_cell",
        "cells_per_block",
    ],
)
@pytest.mark.parametrize(
    "non_list",
    ["list", None, True, 1, (), {}],
)
def test_validate_config_rejects_non_list_hog_settings(
    setting_name: str,
    non_list: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"][setting_name] = non_list

    with pytest.raises(ValueError, match="list"):
        validate_config(valid_config)


def test_validate_config_requires_hog_feature_vector_enabled(
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"]["feature_vector"] = False

    with pytest.raises(ValueError, match="true"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["default", "", None, True, 1, [], (), {}],
)
def test_validate_config_requires_l2_hys_hog_block_norm(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"]["block_norm"] = invalid_value

    with pytest.raises(ValueError, match="L2-Hys|string"):
        validate_config(valid_config)


def test_validate_config_rejects_oversized_hog_cells_per_block(
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"]["cells_per_block"] = [10, 10]

    with pytest.raises(ValueError, match="geometry"):
        validate_config(valid_config)


def test_validate_config_rejects_oversized_hog_pixels_per_cell(
    valid_config: dict,
) -> None:
    valid_config["features"]["hog"]["pixels_per_cell"] = [33, 33]

    with pytest.raises(ValueError, match="geometry"):
        validate_config(valid_config)


def test_validate_config_rejects_horizontally_oversized_hog_geometry(
    valid_config: dict,
) -> None:
    # Produces a 16-by-66 block; exceeds width
    valid_config["features"]["hog"]["pixels_per_cell"] = [8, 33]
    valid_config["features"]["hog"]["cells_per_block"] = [2, 2]

    with pytest.raises(ValueError, match="horizontal"):
        validate_config(valid_config)


def test_validate_config_rejects_vertically_oversized_hog_geometry(
    valid_config: dict,
) -> None:
    # Produces a 72-by-16 block; exceeds height
    valid_config["features"]["hog"]["pixels_per_cell"] = [8, 8]
    valid_config["features"]["hog"]["cells_per_block"] = [9, 2]

    with pytest.raises(ValueError, match="vertical"):
        validate_config(valid_config)


# +++++ LBP +++++
@pytest.mark.parametrize(
    "non_positive_integer_value",
    [
        0,
        None,
        True,
        "24",
    ],
)
@pytest.mark.parametrize(
    "setting_name",
    [
        "histogram_bins",
        "points",
    ],
)
def test_validate_config_rejects_non_positive_lbp_integer_settings(
    setting_name: str,
    non_positive_integer_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["lbp_histogram"][setting_name] = non_positive_integer_value

    with pytest.raises(ValueError, match="integer"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "non_numeric_value",
    [
        None,
        True,
        "3",
    ]
)
def test_validate_config_rejects_non_numeric_lbp_radius(
    non_numeric_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["lbp_histogram"]["radius"] = non_numeric_value

    with pytest.raises(ValueError, match="number"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_positive_values", [0, -0.5])
def test_validate_config_requires_positive_lbp_radius(
    non_positive_values: float,
    valid_config: dict,
) -> None:
    valid_config["features"]["lbp_histogram"]["radius"] = non_positive_values

    with pytest.raises(ValueError, match="positive"):
        validate_config(valid_config)


def test_validate_config_accepts_equivalent_float_lbp_radius(
    valid_config: dict,
) -> None:
    valid_config["features"]["lbp_histogram"]["radius"] = 3.0

    validate_config(valid_config)


@pytest.mark.parametrize(
    "non_finite_radius",
    [float('nan'), float('inf'), float('-inf')]
)
def test_validate_config_rejects_non_finite_lbp_radius(
    non_finite_radius: float,
    valid_config: dict,
) -> None:
    valid_config["features"]["lbp_histogram"]["radius"] = non_finite_radius

    with pytest.raises(ValueError, match="finite"):
        validate_config(valid_config)


def test_validate_config_requires_lbp_bins_to_equal_points_plus_two(
    valid_config: dict,
) -> None:
    points = valid_config["features"]["lbp_histogram"]["points"]
    valid_config["features"]["lbp_histogram"]["histogram_bins"] = points + 1

    with pytest.raises(ValueError, match="points"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["default", "", None, True, 1, [], (), {}],
)
def test_validate_config_requires_uniform_lbp_method(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["lbp_histogram"]["method"] = invalid_value

    with pytest.raises(ValueError, match="uniform|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["default", "", None, True, 1, [], (), {}],
)
def test_validate_config_requires_grayscale_lbp_color_input(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["lbp_histogram"]["color_input"] = invalid_value

    with pytest.raises(ValueError, match="grayscale|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["default", "", None, True, 1, [], (), {}],
)
def test_validate_config_requires_l1_lbp_normalization(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["lbp_histogram"]["normalization"] = invalid_value

    with pytest.raises(ValueError, match="l1|string"):
        validate_config(valid_config)


# +++++ HSV +++++
@pytest.mark.parametrize(
    "invalid_value",
    ["default", "", None, True, 1, [], (), {}],
)
def test_validate_config_requires_per_channel_hsv_mode(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["hsv_histogram"]["mode"] = invalid_value

    with pytest.raises(ValueError, match="per_channel|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["default", "", None, True, 1, [], (), {}],
)
def test_validate_config_requires_l1_hsv_normalization(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["hsv_histogram"]["normalization"] = invalid_value

    with pytest.raises(ValueError, match="l1|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_input",
    [
        [16, 16],
        [],
        {},
        None,
        True,
        "[16, 16, 16]"
    ],
)
def test_validate_config_requires_three_hsv_bins_per_channel_values(
    invalid_input: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["hsv_histogram"]["bins_per_channel"] = invalid_input

    with pytest.raises(ValueError, match="bins per channel"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "non_positive_integer",
    [
        "16",
        None,
        True,
        0,
    ],
)
def test_validate_config_requires_positive_integer_hsv_bins_per_channel(
    non_positive_integer: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["hsv_histogram"]["bins_per_channel"] = [
        16,
        16,
        non_positive_integer,
    ]

    with pytest.raises(ValueError, match="bin"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_configuration",
    [
        # Three sublists but not all sublists are pairs
        [
            [0, 180],
            [0, 256],
            [0],
        ],

        # Two pairs
        [
            [0, 180],
            [0, 256],
        ],

        # Three pairs of non-integers
        [
            ['a', 'b'],
            [True, False],
            ["lower", "upper"],
        ],
        None,
        True,
        "channel_ranges",
    ],
)
def test_validate_config_requires_three_numeric_hsv_channel_range_pairs(
    invalid_configuration: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["hsv_histogram"]["channel_ranges"] = invalid_configuration

    with pytest.raises(ValueError, match="channel range"):
        validate_config(valid_config)


def test_validate_config_rejects_reversed_hsv_channel_range_bounds(
    valid_config: dict,
) -> None:
    valid_config["features"]["hsv_histogram"]["channel_ranges"] = [
        [0, 180],
        [0, 256],
        [256, 0],
    ]

    with pytest.raises(ValueError, match="bound"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "non_finite_bound",
    [float('nan'), float('inf'), float('-inf')]
)
def test_validate_config_rejects_non_finite_hsv_bounds(
    non_finite_bound: float,
    valid_config: dict,
) -> None:
    valid_config["features"]["hsv_histogram"]["channel_ranges"] = [
        [0, 180],
        [0, 256],
        [non_finite_bound, 256],
    ]

    with pytest.raises(ValueError, match="finite"):
        validate_config(valid_config)


def test_validate_config_requires_expected_hsv_channel_ranges(
    valid_config: dict,
) -> None:
    valid_config["features"]["hsv_histogram"]["channel_ranges"] = [
        [0, 1],
        [0, 1],
        [0, 1],
    ]

    with pytest.raises(ValueError, match="configuration"):
        validate_config(valid_config)


# +++++ CACHE +++++
@pytest.mark.parametrize(
    "non_dictionary_value",
    [None, True, 1, "Dictionary", ["feature", "cache"]],
)
def test_validate_config_rejects_non_dictionary_feature_cache_settings(
    non_dictionary_value: object,
    valid_config: dict
) -> None:
    valid_config["features"]["cache"] = non_dictionary_value

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "cache_key",
    [
        "enabled",
        "format",
        "compressed",
        "invalidate_on_config_change",
        "invalidate_on_manifest_change",
    ],
)
def test_validate_config_rejects_missing_feature_cache_keys(
    cache_key: str,
    valid_config: dict
) -> None:
    valid_config["features"]["cache"].pop(cache_key)

    with pytest.raises(ValueError, match="key"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    [
        "enabled",
        "compressed",
    ],
)
@pytest.mark.parametrize(
    "non_boolean_value",
    ["True", None, 1, [], (), {}],
)
def test_validate_config_rejects_non_boolean_feature_cache_settings(
    setting_name: str,
    non_boolean_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["cache"][setting_name] = non_boolean_value

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    [
        "enabled",
        "compressed",
    ],
)
def test_validate_config_allows_disabled_boolean_feature_cache_settings(
    setting_name: str,
    valid_config: dict,
) -> None:
    valid_config["features"]["cache"][setting_name] = False

    validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["nc", "", None, True, 1, [], {}],
)
def test_validate_config_requires_npz_cache_file_format(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["features"]["cache"]["format"] = invalid_value

    with pytest.raises(ValueError, match="npz|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalidation_switch",
    [
        "invalidate_on_config_change",
        "invalidate_on_manifest_change",
    ],
)
@pytest.mark.parametrize(
    "non_true_value",
    [False, 1, None, "True"],
)
def test_validate_config_requires_invalidation_switches_enabled(
    invalidation_switch: str,
    non_true_value: object,
    valid_config: dict
) -> None:
    valid_config["features"]["cache"][invalidation_switch] = non_true_value

    with pytest.raises(ValueError, match="true"):
        validate_config(valid_config)


# ====================================
# CROSS-VALIDATION
# ====================================
@pytest.mark.parametrize("non_dictionary", [None, True, 1, "cross-validation", [], ()])
def test_validate_config_requires_cross_validation_dictionary(
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_strategy",
    ["StratifiedKFold", "KFold", "", None, True, 1, [], {}],
)
def test_validate_config_requires_stratified_group_k_fold(
    invalid_strategy: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["strategy"] = invalid_strategy

    with pytest.raises(ValueError, match="StratifiedGroupKFold|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_group_key",
    ["canonical_patient_id", "patient_id", "sha256", "", None, True, 1, [], {}],
)
def test_validate_config_requires_merged_leakage_group_key(
    invalid_group_key: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["group_key"] = invalid_group_key

    with pytest.raises(ValueError, match="leakage_group_id|string"):
        validate_config(valid_config)


def test_pipeline_config_limits_cross_validation_to_training_partition(
    valid_config: dict,
) -> None:
    assert valid_config["cross_validation"]["data_scope"] == "training_partition"


@pytest.mark.parametrize(
    "invalid_data_scope",
    ["train_plus_validation", "complete_manifest", "", None, True, 1, [], {}],
)
def test_validate_config_requires_training_partition_cross_validation_scope(
    invalid_data_scope: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["data_scope"] = invalid_data_scope

    with pytest.raises(ValueError, match="data scope"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_folds",
    [None, True, "5", 1, 2, 4, 6],
)
def test_validate_config_requires_exactly_five_integer_folds(
    invalid_folds: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["folds"] = invalid_folds

    with pytest.raises(ValueError, match="folds"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_boolean", ["True", None, 1, [], (), {}])
def test_validate_config_rejects_non_boolean_cross_validation_shuffle(
    non_boolean: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["shuffle"] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


def test_validate_config_requires_cross_validation_shuffle_enabled(
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["shuffle"] = False

    with pytest.raises(ValueError, match="shuffle must be true"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_seed",
    [None, True, "42", -1, 2**32],
)
def test_validate_config_rejects_invalid_cross_validation_seed(
    invalid_seed: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["random_seed"] = invalid_seed

    with pytest.raises(ValueError, match="seed"):
        validate_config(valid_config)


def test_validate_config_requires_cross_validation_seed_to_match_project_seed(
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["random_seed"] = 7

    with pytest.raises(ValueError, match="match project seed"):
        validate_config(valid_config)


@pytest.mark.parametrize("invalid_metric", ["accuracy", "", None, True, 1, [], {}])
def test_validate_config_requires_recall_as_primary_metric(
    invalid_metric: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["primary_metric"] = invalid_metric

    with pytest.raises(ValueError, match="recall|string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_value",
    ["precision", "", None, True, 1, [], {}],
)
def test_validate_config_requires_f1_as_secondary_metric(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["secondary_metric"] = invalid_value

    with pytest.raises(ValueError, match="f1|string"):
        validate_config(valid_config)


@pytest.mark.parametrize("invalid_label", [None, True, "1", 0, -1])
def test_validate_config_requires_positive_label_one(
    invalid_label: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["positive_label"] = invalid_label

    with pytest.raises(ValueError, match="positive label"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_list", [None, True, 1, "recall", (), {}])
def test_validate_config_requires_reported_metrics_list(
    non_list: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["reported_metrics"] = non_list

    with pytest.raises(ValueError, match="list"):
        validate_config(valid_config)


def test_validate_config_rejects_missing_reported_metric(valid_config: dict) -> None:
    valid_config["cross_validation"]["reported_metrics"].remove("specificity")

    with pytest.raises(ValueError, match="exactly match"):
        validate_config(valid_config)


def test_validate_config_rejects_extra_reported_metric(valid_config: dict) -> None:
    valid_config["cross_validation"]["reported_metrics"].append("log_loss")

    with pytest.raises(ValueError, match="exactly match"):
        validate_config(valid_config)


def test_validate_config_rejects_duplicate_reported_metric(valid_config: dict) -> None:
    valid_config["cross_validation"]["reported_metrics"].append("recall")

    with pytest.raises(ValueError, match="duplicate"):
        validate_config(valid_config)


@pytest.mark.parametrize("invalid_metric", [None, True, 1, [], {}])
def test_validate_config_requires_reported_metric_strings(
    invalid_metric: object,
    valid_config: dict,
) -> None:
    valid_config["cross_validation"]["reported_metrics"][0] = invalid_metric

    with pytest.raises(ValueError, match="string"):
        validate_config(valid_config)


# ====================================
# TRAINING
# ====================================
@pytest.mark.parametrize("non_dictionary", [None, True, 1, "training", [], ()])
def test_validate_config_requires_training_dictionary(
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["training"] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


def test_pipeline_config_refits_the_policy_selected_candidate(
    valid_config: dict,
) -> None:
    assert "refit_metric" not in valid_config["training"]
    assert valid_config["training"]["refit_selected_candidate"] is True


def test_pipeline_config_locks_classical_selection_benchmark(
    valid_config: dict,
) -> None:
    assert valid_config["training"]["selection_benchmark"] == {
        "data_scope": "training_partition",
        "sample_count": 128,
        "warmup_rounds": 3,
        "measured_rounds": 20,
        "random_seed": 42,
        "latency_statistic": "mean_seconds_per_image",
        "serialization_format": "joblib",
        "serialization_compression": 3,
    }


def test_pipeline_config_locks_measured_cnn_hardware_feasibility(
    valid_config: dict,
) -> None:
    assert valid_config["training"]["cnn_hardware_feasibility"] == {
        "data_scope": "training_partition",
        "backbones": ["efficientnet_b0", "resnet50"],
        "device_backend": "directml",
        "batch_size": 8,
        "warmup_batches": 1,
        "measured_batches": 3,
        "random_seed": 42,
    }


def test_pipeline_config_locks_efficientnet_b0_as_the_cnn_backbone(
    valid_config: dict,
) -> None:
    assert valid_config["models"]["cnn"]["backbone"] == "efficientnet_b0"
    assert valid_config["models"]["cnn"]["pretrained_weight_identifier"] == (
        "EfficientNet_B0_Weights.IMAGENET1K_V1"
    )
    assert valid_config["artifacts"]["registry"]["cnn"][
        "allowed_backbones"
    ] == ["efficientnet_b0"]


def test_pipeline_config_locks_two_stage_cnn_training_protocol(
    valid_config: dict,
) -> None:
    assert valid_config["models"]["cnn"]["training_protocol"] == {
        "objective": "bce_with_logits",
        "optimizer": "adamw",
        "weight_decay": 0.0001,
        "device_backend": "directml",
        "batch_size": 8,
        "seeds": [42, 43, 44],
        "data_loader_workers": 0,
        "early_stopping": {
            "monitor": "validation_bce",
            "patience": 4,
            "restore_best": True,
        },
        "stage1": {
            "max_epochs": 15,
            "learning_rate": 0.001,
            "trainable_scope": "classification_head",
        },
        "stage2": {
            "max_epochs": 20,
            "learning_rate": 0.00001,
            "trainable_scope": "final_feature_stage_and_head",
        },
    }


def test_validate_config_rejects_changed_cnn_early_stopping_patience(
    valid_config: dict,
) -> None:
    valid_config["models"]["cnn"]["training_protocol"]["early_stopping"][
        "patience"
    ] = 5

    with pytest.raises(ValueError, match="training protocol"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("setting_name", "invalid_value"),
    [
        ("backbone", "resnet50"),
        ("pretrained_weight_identifier", "ResNet50_Weights.IMAGENET1K_V2"),
    ],
)
def test_validate_config_rejects_unselected_cnn_backbone_contract(
    setting_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["models"]["cnn"][setting_name] = invalid_value

    with pytest.raises(ValueError, match="Model cnn"):
        validate_config(valid_config)


def test_validate_config_rejects_changed_cnn_hardware_batch_size(
    valid_config: dict,
) -> None:
    valid_config["training"]["cnn_hardware_feasibility"]["batch_size"] = 16

    with pytest.raises(ValueError, match="CNN hardware feasibility"):
        validate_config(valid_config)


def test_validate_config_requires_selected_candidate_refit(
    valid_config: dict,
) -> None:
    valid_config["training"]["refit_selected_candidate"] = False

    with pytest.raises(ValueError, match="refit selected candidate"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("setting_path", "invalid_value"),
    [
        (("fit_scope",), "training_partition"),
        (
            ("classical_candidates", "gaussian_naive_bayes"),
            "gaussian_naive_bayes-05",
        ),
        (("classical_candidates", "random_forest"), "random_forest-21"),
        (("classical_candidates", "svm"), "svm-rbf-16"),
        (("cnn", "backbone"), "resnet50"),
        (("cnn", "random_seed"), 43),
        (("cnn", "stage1_epochs"), 8),
        (("cnn", "stage2_epochs"), 21),
        (("cnn", "early_stopping"), True),
        (("cnn", "augmentation_scope"), "training_partition_only"),
        (("cnn", "epoch_count_source"), "best_seed"),
    ],
)
def test_validate_config_requires_locked_final_refit_protocol(
    setting_path: tuple[str, ...],
    invalid_value: object,
    valid_config: dict,
) -> None:
    target = valid_config["training"]["final_refit"]
    for setting_name in setting_path[:-1]:
        target = target[setting_name]
    target[setting_path[-1]] = invalid_value

    with pytest.raises(ValueError, match="final refit.*locked protocol"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_boolean", ["False", None, 0, 1, [], (), {}])
@pytest.mark.parametrize(
    ("section", "setting_name"),
    [
        ("training", "refit_selected_candidate"),
        ("training", "return_train_score"),
        ("quick_mode", "enabled"),
    ],
)
def test_validate_config_rejects_non_boolean_training_settings(
    section: str,
    setting_name: str,
    non_boolean: object,
    valid_config: dict,
) -> None:
    if section == "training":
        valid_config["training"][setting_name] = non_boolean
    else:
        valid_config["training"][section][setting_name] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("section", "setting_name"),
    [
        ("training", "return_train_score"),
        ("quick_mode", "enabled"),
    ],
)
def test_validate_config_allows_either_training_boolean_value(
    section: str,
    setting_name: str,
    valid_config: dict,
) -> None:
    if section == "training":
        current = valid_config["training"][setting_name]
        valid_config["training"][setting_name] = not current
    else:
        current = valid_config["training"][section][setting_name]
        valid_config["training"][section][setting_name] = not current

    validate_config(valid_config)


@pytest.mark.parametrize("invalid_n_jobs", [None, True, 0, "-1", -2])
def test_validate_config_rejects_invalid_n_jobs(
    invalid_n_jobs: object,
    valid_config: dict,
) -> None:
    valid_config["training"]["n_jobs"] = invalid_n_jobs

    with pytest.raises(ValueError, match="n_jobs"):
        validate_config(valid_config)


@pytest.mark.parametrize("valid_n_jobs", [-1, 1, 2])
def test_validate_config_accepts_supported_n_jobs(
    valid_n_jobs: int,
    valid_config: dict,
) -> None:
    valid_config["training"]["n_jobs"] = valid_n_jobs

    validate_config(valid_config)


@pytest.mark.parametrize("invalid_error_score", ["nan", "", None, True, 1, [], {}])
def test_validate_config_requires_raise_error_score(
    invalid_error_score: object,
    valid_config: dict,
) -> None:
    valid_config["training"]["error_score"] = invalid_error_score

    with pytest.raises(ValueError, match="raise|string"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_dictionary", [None, True, 1, "quick", [], ()])
def test_validate_config_requires_quick_mode_dictionary(
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["training"]["quick_mode"] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize("invalid_maximum", [None, True, "2000", 0, -1])
def test_validate_config_requires_positive_quick_mode_maximum_samples(
    invalid_maximum: object,
    valid_config: dict,
) -> None:
    valid_config["training"]["quick_mode"]["maximum_samples"] = invalid_maximum

    with pytest.raises(ValueError, match="maximum samples"):
        validate_config(valid_config)


# ====================================
# MODELS
# ====================================
MODEL_KEYS = (
    "gaussian_naive_bayes",
    "random_forest",
    "svm",
    "cnn",
)
CLASSICAL_PIPELINE_POLICIES = (
    ("gaussian_naive_bayes", "standard", "fold"),
    ("random_forest", "none", None),
    ("svm", "standard", "fold"),
)
COMMON_CLASSICAL_SELECTION_POLICY = {
    "primary_metric": "mean_recall",
    "primary_direction": "maximize",
    "recall_window_absolute": 0.005,
    "secondary_metric": "mean_f1",
    "secondary_direction": "maximize",
    "tertiary_metric": "recall_variability",
    "tertiary_direction": "minimize",
}
CLASSICAL_FINAL_TIE_BREAKERS = [
    "lowest_mean_inference_latency",
    "smallest_serialized_artifact",
    "ascending_serialized_parameters",
]
EXPECTED_CLASSICAL_SEARCHES = {
    "gaussian_naive_bayes": {
        "method": "exhaustive",
        "candidate_count": 7,
        "fold_source": "cross_validation",
        "selection_policy": COMMON_CLASSICAL_SELECTION_POLICY
        | {"final_tie_breakers": CLASSICAL_FINAL_TIE_BREAKERS},
        "parameter_space": {
            "var_smoothing": [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]
        },
    },
    "random_forest": {
        "method": "randomized",
        "candidate_count": 30,
        "fold_source": "cross_validation",
        "random_seed": 42,
        "selection_policy": COMMON_CLASSICAL_SELECTION_POLICY
        | {"final_tie_breakers": CLASSICAL_FINAL_TIE_BREAKERS},
        "parameter_space": {
            "n_estimators": [200, 400, 600],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", "log2", None],
            "class_weight": [None, "balanced", "balanced_subsample"],
        },
    },
    "svm": {
        "method": "exhaustive",
        "candidate_count": 21,
        "fold_source": "cross_validation",
        "selection_policy": COMMON_CLASSICAL_SELECTION_POLICY
        | {
            "final_tie_breakers": [
                "prefer_linear_kernel",
                "ascending_serialized_parameters",
            ]
        },
        "parameter_space": {
            "linear": {
                "estimator": "LinearSVC",
                "C": [0.001, 0.01, 0.1, 1, 10],
                "fixed_parameters": {
                    "loss": "squared_hinge",
                    "penalty": "l2",
                    "dual": "auto",
                    "max_iter": 10000,
                    "class_weight": None,
                },
            },
            "rbf": {
                "estimator": "SVC",
                "C": [0.1, 1, 10, 100],
                "gamma": ["scale", 0.0001, 0.001, 0.01],
                "fixed_parameters": {
                    "kernel": "rbf",
                    "probability": False,
                    "class_weight": None,
                },
            },
        },
    },
}
EXPECTED_MODEL_SCORE_CONTRACTS = {
    "gaussian_naive_bayes": {
        "type": "positive_class_probability",
        "calibrated": False,
        "decision_rule": "higher_class_score",
        "decision_boundary": None,
    },
    "random_forest": {
        "type": "positive_class_probability",
        "calibrated": False,
        "decision_rule": "higher_class_score",
        "decision_boundary": None,
    },
    "svm": {
        "type": "decision_margin",
        "calibrated": False,
        "decision_rule": "greater_than_or_equal",
        "decision_boundary": 0.0,
    },
    "cnn": {
        "type": "sigmoid_probability",
        "calibrated": False,
        "decision_rule": "greater_than_or_equal",
        "decision_boundary": 0.5,
    },
}
REMOVED_MODEL_KEYS = (
    "logistic_regression",
    "decision_tree",
    "knn",
)


@pytest.mark.parametrize(
    ("model_key", "expected_scaling", "expected_scaler_fit_scope"),
    CLASSICAL_PIPELINE_POLICIES,
)
def test_pipeline_config_declares_classical_baseline_pipeline_policies(
    model_key: str,
    expected_scaling: str,
    expected_scaler_fit_scope: str | None,
    valid_config: dict,
) -> None:
    pipeline_config = valid_config["models"][model_key]["baseline_pipeline"]

    assert pipeline_config == {
        "scaling": expected_scaling,
        "scaler_fit_scope": expected_scaler_fit_scope,
        "pca": False,
    }


@pytest.mark.parametrize(
    ("model_key", "setting_name", "invalid_value", "error_match"),
    [
        ("gaussian_naive_bayes", "scaling", "none", "scaling"),
        ("gaussian_naive_bayes", "scaler_fit_scope", "global", "fit scope"),
        ("random_forest", "scaling", "standard", "scaling"),
        ("random_forest", "scaler_fit_scope", "fold", "fit scope"),
        ("svm", "scaling", "none", "scaling"),
        ("svm", "scaler_fit_scope", "global", "fit scope"),
        ("gaussian_naive_bayes", "pca", True, "PCA"),
        ("random_forest", "pca", True, "PCA"),
        ("svm", "pca", True, "PCA"),
    ],
)
def test_validate_config_requires_classical_baseline_pipeline_policies(
    model_key: str,
    setting_name: str,
    invalid_value: object,
    error_match: str,
    valid_config: dict,
) -> None:
    valid_config["models"][model_key]["baseline_pipeline"][setting_name] = (
        invalid_value
    )

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


def test_pipeline_config_removes_global_search_and_pca_settings(
    valid_config: dict,
) -> None:
    assert "search_method" not in valid_config["training"]
    assert "pca" not in valid_config["training"]


@pytest.mark.parametrize("model_key", EXPECTED_CLASSICAL_SEARCHES)
def test_pipeline_config_declares_locked_classical_searches(
    model_key: str,
    valid_config: dict,
) -> None:
    assert (
        valid_config["models"][model_key]["search"]
        == EXPECTED_CLASSICAL_SEARCHES[model_key]
    )


@pytest.mark.parametrize(
    ("model_key", "setting_name", "invalid_value", "error_match"),
    [
        ("gaussian_naive_bayes", "method", "randomized", "search method"),
        ("gaussian_naive_bayes", "candidate_count", 6, "candidate count"),
        ("random_forest", "method", "exhaustive", "search method"),
        ("random_forest", "candidate_count", 29, "candidate count"),
        ("random_forest", "random_seed", 7, "random seed"),
        ("svm", "method", "randomized", "search method"),
        ("svm", "candidate_count", 20, "candidate count"),
    ],
)
def test_validate_config_requires_locked_classical_search_settings(
    model_key: str,
    setting_name: str,
    invalid_value: object,
    error_match: str,
    valid_config: dict,
) -> None:
    valid_config["models"][model_key]["search"][setting_name] = invalid_value

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


def test_validate_config_requires_locked_random_forest_search_seed(
    valid_config: dict,
) -> None:
    valid_config["project"]["random_seed"] = 7
    valid_config["data"]["split"]["random_seed"] = 7
    valid_config["cross_validation"]["random_seed"] = 7
    valid_config["models"]["random_forest"]["search"]["random_seed"] = 7

    with pytest.raises(ValueError, match="Random Forest search random seed must be 42"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "model_key",
    ["gaussian_naive_bayes", "random_forest", "svm"],
)
def test_validate_config_requires_shared_grouped_fold_source(
    model_key: str,
    valid_config: dict,
) -> None:
    valid_config["models"][model_key]["search"]["fold_source"] = "independent"

    with pytest.raises(ValueError, match="fold source"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("model_key", "setting_name", "invalid_value"),
    [
        ("gaussian_naive_bayes", "recall_window_absolute", 0.0),
        ("random_forest", "secondary_metric", "precision"),
        ("svm", "final_tie_breakers", ["prefer_linear_kernel"]),
    ],
)
def test_validate_config_requires_locked_candidate_selection_policy(
    model_key: str,
    setting_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["models"][model_key]["search"]["selection_policy"][
        setting_name
    ] = invalid_value

    with pytest.raises(ValueError, match="selection policy"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("model_key", "mutation", "error_match"),
    [
        ("gaussian_naive_bayes", ("var_smoothing", [1e-9]), "parameter space"),
        ("random_forest", ("n_estimators", [100]), "parameter space"),
        ("svm", ("linear", {}), "parameter space"),
    ],
)
def test_validate_config_requires_locked_classical_search_spaces(
    model_key: str,
    mutation: tuple[str, object],
    error_match: str,
    valid_config: dict,
) -> None:
    setting_name, invalid_value = mutation
    valid_config["models"][model_key]["search"]["parameter_space"][
        setting_name
    ] = invalid_value

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("setting_name", "invalid_value"),
    [
        ("min_samples_leaf", True),
        ("min_samples_split", 2.0),
        ("n_estimators", 200.0),
    ],
)
def test_validate_config_compares_search_space_scalar_types_strictly(
    setting_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["models"]["random_forest"]["search"]["parameter_space"][
        setting_name
    ][0] = invalid_value

    with pytest.raises(ValueError, match="parameter space"):
        validate_config(valid_config)


def test_validate_config_rejects_boolean_svm_c_value(
    valid_config: dict,
) -> None:
    valid_config["models"]["svm"]["search"]["parameter_space"]["linear"][
        "C"
    ][3] = True

    with pytest.raises(ValueError, match="parameter space"):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", EXPECTED_MODEL_SCORE_CONTRACTS)
def test_pipeline_config_declares_native_model_score_contracts(
    model_key: str,
    valid_config: dict,
) -> None:
    assert (
        valid_config["models"][model_key]["score"]
        == EXPECTED_MODEL_SCORE_CONTRACTS[model_key]
    )


@pytest.mark.parametrize(
    ("model_key", "setting_name", "invalid_value", "error_match"),
    [
        ("gaussian_naive_bayes", "type", "decision_margin", "score type"),
        ("random_forest", "decision_boundary", 0.5, "decision boundary"),
        ("svm", "decision_boundary", 0.5, "decision boundary"),
        ("cnn", "decision_boundary", 0.0, "decision boundary"),
    ],
)
def test_validate_config_requires_native_model_score_contracts(
    model_key: str,
    setting_name: str,
    invalid_value: object,
    error_match: str,
    valid_config: dict,
) -> None:
    valid_config["models"][model_key]["score"][setting_name] = invalid_value

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", EXPECTED_MODEL_SCORE_CONTRACTS)
def test_validate_config_requires_uncalibrated_baseline_scores(
    model_key: str,
    valid_config: dict,
) -> None:
    valid_config["models"][model_key]["score"]["calibrated"] = True

    with pytest.raises(ValueError, match="calibrated"):
        validate_config(valid_config)


def test_pipeline_config_has_no_global_decision_threshold(
    valid_config: dict,
) -> None:
    assert "default_decision_threshold" not in valid_config["evaluation"]


def test_pipeline_config_uses_generic_model_score_wording(
    valid_config: dict,
) -> None:
    assert valid_config["dashboard"]["score_label"] == "Model score"
    assert "confidence" not in valid_config["dashboard"]["score_label"].casefold()
    assert "probability" not in valid_config["dashboard"]["score_label"].casefold()


@pytest.mark.parametrize("non_dictionary", [None, True, 1, "models", [], ()])
def test_validate_config_requires_models_dictionary(
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["models"] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


def test_validate_config_rejects_unknown_model_keys(valid_config: dict) -> None:
    valid_config["models"]["unexpected_model"] = {}

    with pytest.raises(ValueError, match="model allowlist"):
        validate_config(valid_config)


@pytest.mark.parametrize("removed_model_key", REMOVED_MODEL_KEYS)
def test_validate_config_rejects_removed_model_keys(
    removed_model_key: str,
    valid_config: dict,
) -> None:
    valid_config["models"][removed_model_key] = {
        "display_name": "Removed model",
        "enabled": True,
    }

    with pytest.raises(ValueError, match="model allowlist"):
        validate_config(valid_config)


def test_validate_config_rejects_missing_model_keys(valid_config: dict) -> None:
    valid_config["models"].pop("random_forest")

    with pytest.raises(ValueError, match="model allowlist"):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", MODEL_KEYS)
@pytest.mark.parametrize(
    "non_dictionary",
    [None, True, 1, "model", [], ()],
)
def test_validate_config_requires_model_entries_to_be_dictionaries(
    model_key: str,
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["models"][model_key] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", MODEL_KEYS)
@pytest.mark.parametrize("invalid_value", [False, "True", None, 1, [], (), {}])
def test_validate_config_requires_models_enabled(
    model_key: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["models"][model_key]["enabled"] = invalid_value

    with pytest.raises(ValueError, match="enabled|boolean"):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", MODEL_KEYS)
@pytest.mark.parametrize(
    "invalid_value",
    ["", "   ", "\t\n", None, True, 1, [], (), {}],
)
def test_validate_config_requires_valid_model_display_names(
    model_key: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["models"][model_key]["display_name"] = invalid_value

    with pytest.raises(ValueError, match="string"):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", MODEL_KEYS)
@pytest.mark.parametrize(
    "legacy_setting",
    [
        "scale_features",
        "pca_variance_options",
        "search_iterations",
        "fixed_parameters",
        "search_space",
    ],
)
def test_validate_config_rejects_legacy_shared_model_settings(
    model_key: str,
    legacy_setting: str,
    valid_config: dict,
) -> None:
    valid_config["models"][model_key][legacy_setting] = "legacy value"

    with pytest.raises(ValueError, match="unknown key"):
        validate_config(valid_config)


# ====================================
# EVALUATION
# ====================================
@pytest.mark.parametrize("non_dictionary", [None, True, 1, "evaluation", [], ()])
def test_validate_config_requires_evaluation_dictionary(
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["evaluation"] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize("invalid_value", [0, -1, 2, None, True, "1", [], {}])
def test_validate_config_requires_one_final_test_evaluation_run(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["evaluation"]["final_test_evaluation_runs"] = invalid_value

    with pytest.raises(ValueError, match="Final test evaluation runs"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    ["latency_warmup_runs", "latency_measurement_runs"],
)
@pytest.mark.parametrize("invalid_value", [0, -1, None, True, "3", [], {}])
def test_validate_config_requires_positive_integer_timing_counts(
    setting_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["evaluation"][setting_name] = invalid_value

    with pytest.raises(ValueError, match="integer|positive"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "setting_name",
    [
        "optimize_threshold_on_validation",
        "save_predictions",
        "save_confusion_matrix",
        "save_roc_curve",
        "save_model_comparison",
    ],
)
@pytest.mark.parametrize("non_boolean", ["True", None, 0, 1, [], (), {}])
def test_validate_config_requires_boolean_evaluation_switches(
    setting_name: str,
    non_boolean: object,
    valid_config: dict,
) -> None:
    valid_config["evaluation"][setting_name] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


def test_validate_config_rejects_threshold_optimization(
    valid_config: dict,
) -> None:
    valid_config["evaluation"]["optimize_threshold_on_validation"] = True

    with pytest.raises(ValueError, match="Threshold optimization.*false"):
        validate_config(valid_config)


def test_validate_config_locks_classical_validation_investigation_policy() -> None:
    valid_config = load_config("configs/pipeline.json")

    assert valid_config["evaluation"]["classical_validation"] == {
        "fit_scope": "training_partition",
        "evaluation_scope": "validation_partition_once",
        "selection_effect": "report_only_no_reselection",
        "degeneracy_policy": {
            "one_class_prediction_status": "degenerate",
            "severe_positive_bias_specificity_below": 0.1,
            "severe_positive_bias_predicted_positive_rate_above": 0.9,
        },
    }


@pytest.mark.parametrize(
    ("setting_name", "invalid_value"),
    [
        ("severe_positive_bias_specificity_below", 0.0),
        ("severe_positive_bias_specificity_below", True),
        ("severe_positive_bias_predicted_positive_rate_above", 1.0),
    ],
)
def test_validate_config_rejects_invalid_classical_validation_bias_thresholds(
    setting_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["evaluation"]["classical_validation"]["degeneracy_policy"][
        setting_name
    ] = invalid_value

    with pytest.raises(ValueError, match="Classical validation"):
        validate_config(valid_config)


# ====================================
# ARTIFACTS
# ====================================
def _expected_classical_artifact_compatibility(model_key: str) -> dict:
    return {
        "feature_schema_version": 1,
        "feature_set_fingerprint_source": (
            f"generated_features.{model_key}.feature_set_fingerprint"
        ),
        "preprocessing_fingerprint_sources": [
            "image_preprocessing.shared",
            "image_preprocessing.classical",
        ],
        "split_fingerprint_source": "generated_manifest.split_fingerprint",
        "required_package_versions": [
            "python",
            "numpy",
            "Pillow",
            "opencv-python-headless",
            "scikit-image",
            "scikit-learn",
            "joblib",
        ],
    }


EXPECTED_CNN_ARTIFACT_COMPATIBILITY = {
    "transform_fingerprint_sources": [
        "image_preprocessing.shared",
        "image_preprocessing.cnn",
    ],
    "split_fingerprint_source": "generated_manifest.split_fingerprint",
    "required_package_versions": [
        "python",
        "numpy",
        "Pillow",
        "opencv-python-headless",
        "torch",
        "torchvision",
    ],
}
EXPECTED_CLASSICAL_ARTIFACT_ENTRY = {
    "model_family": "classical",
    "artifact_type": "sklearn_pipeline_joblib",
    "artifact_filename": "pipeline.joblib",
    "framework": "scikit-learn",
    "metadata_schema_version": 3,
    "joblib_compression": 3,
}
EXPECTED_CNN_ARTIFACT_ENTRY = {
    "model_family": "cnn",
    "artifact_type": "pytorch_state_dict_weights_only",
    "artifact_filename": "weights.pt",
    "framework": "pytorch_torchvision",
    "metadata_schema_version": 3,
    "allowed_backbones": ["efficientnet_b0"],
    "compatibility": EXPECTED_CNN_ARTIFACT_COMPATIBILITY,
}


def test_pipeline_config_declares_explicit_trusted_artifact_registry(
    valid_config: dict,
) -> None:
    artifacts = valid_config["artifacts"]

    assert set(artifacts["registry"]) == set(MODEL_KEYS)
    assert artifacts["metadata_filename"] == "metadata.json"
    assert artifacts["final_artifact_subdirectory"] == "final"
    assert artifacts["trusted_local_artifacts_only"] is True
    assert artifacts["lifecycle"] == {
        "artifact_role": "development_demo",
        "training_scope": "training_partition",
        "evaluation_evidence_scope": "validation_only",
        "final_test_evidence_present": False,
    }
    assert artifacts["lifecycle_profiles"] == {
        "development_demo": artifacts["lifecycle"],
        "final_refit_pending_test": {
            "artifact_role": "final_refit",
            "training_scope": "train_plus_validation",
            "evaluation_evidence_scope": "none",
            "final_test_evidence_present": False,
        },
        "final_evaluated": {
            "artifact_role": "final_refit",
            "training_scope": "train_plus_validation",
            "evaluation_evidence_scope": "heldout_test_once",
            "final_test_evidence_present": True,
        },
    }
    for model_key in MODEL_KEYS[:-1]:
        assert artifacts["registry"][model_key] == {
            **EXPECTED_CLASSICAL_ARTIFACT_ENTRY,
            "compatibility": _expected_classical_artifact_compatibility(model_key),
        }
    assert artifacts["registry"]["cnn"] == EXPECTED_CNN_ARTIFACT_ENTRY


@pytest.mark.parametrize("non_dictionary", [None, True, 1, "artifacts", [], ()])
def test_validate_config_requires_artifacts_dictionary(
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("invalid_value", "error_match"),
    [
        (None, "integer"),
        (True, "integer"),
        ("1", "integer"),
        (999, "Artifacts schema"),
    ],
)
def test_validate_config_rejects_invalid_artifact_schema_version(
    invalid_value: object,
    error_match: str,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["schema_version"] = invalid_value

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


@pytest.mark.parametrize("setting_name", ["metadata_filename"])
@pytest.mark.parametrize(
    "invalid_value",
    [None, True, 1, []],
)
def test_validate_config_requires_artifact_filename_strings(
    setting_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"][setting_name] = invalid_value

    with pytest.raises(ValueError, match="string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "unsafe_filename",
    [
        "../metadata.json",
        "models/metadata.json",
        r"models\metadata.json",
        r"C:\models\metadata.json",
        "CON.json",
        "metadata.json.",
    ],
)
def test_validate_config_rejects_unsafe_artifact_filenames(
    unsafe_filename: str,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["metadata_filename"] = unsafe_filename

    with pytest.raises(ValueError, match="safe basename"):
        validate_config(valid_config)


@pytest.mark.parametrize("invalid_filename", [".json", "metadata.joblib"])
def test_validate_config_requires_artifact_filename_suffixes(
    invalid_filename: str,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["metadata_filename"] = invalid_filename

    with pytest.raises(ValueError, match=r"\.json"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_dictionary", [None, True, 1, "registry", [], ()])
def test_validate_config_requires_artifact_registry_dictionary(
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_registry_keys",
    [
        MODEL_KEYS[:-1],
        (*MODEL_KEYS, "logistic_regression"),
    ],
)
def test_validate_config_requires_exact_artifact_registry_keys(
    invalid_registry_keys: tuple[str, ...],
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"] = {
        model_key: EXPECTED_CLASSICAL_ARTIFACT_ENTRY
        for model_key in invalid_registry_keys
    }

    with pytest.raises(ValueError, match="artifact registry allowlist"):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", MODEL_KEYS)
@pytest.mark.parametrize("non_dictionary", [None, True, 1, "artifact", [], ()])
def test_validate_config_requires_artifact_entries_to_be_dictionaries(
    model_key: str,
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"][model_key] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", MODEL_KEYS[:-1])
@pytest.mark.parametrize(
    ("setting_name", "invalid_value", "error_match"),
    [
        ("model_family", "cnn", "model family"),
        ("artifact_type", "pytorch_state_dict_weights_only", "artifact type"),
        ("artifact_filename", "weights.pt", "artifact filename"),
        ("framework", "pytorch_torchvision", "framework"),
    ],
)
def test_validate_config_rejects_cross_wired_classical_artifact_settings(
    model_key: str,
    setting_name: str,
    invalid_value: str,
    error_match: str,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"][model_key][setting_name] = invalid_value

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("setting_name", "invalid_value", "error_match"),
    [
        ("model_family", "classical", "model family"),
        ("artifact_type", "sklearn_pipeline_joblib", "artifact type"),
        ("artifact_filename", "pipeline.joblib", "artifact filename"),
        ("framework", "scikit-learn", "framework"),
    ],
)
def test_validate_config_rejects_cross_wired_cnn_artifact_settings(
    setting_name: str,
    invalid_value: str,
    error_match: str,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"]["cnn"][setting_name] = invalid_value

    with pytest.raises(ValueError, match=error_match):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", MODEL_KEYS)
@pytest.mark.parametrize("invalid_value", [None, True, "3", 0, 1, 2, [], {}])
def test_validate_config_requires_supported_metadata_schema_version(
    model_key: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"][model_key][
        "metadata_schema_version"
    ] = invalid_value

    with pytest.raises(ValueError, match="metadata schema version"):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", MODEL_KEYS[:-1])
@pytest.mark.parametrize("invalid_value", [None, True, "3", -1, 10, [], {}])
def test_validate_config_rejects_invalid_joblib_compression(
    model_key: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"][model_key][
        "joblib_compression"
    ] = invalid_value

    with pytest.raises(ValueError, match="compression"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_boolean", ["True", None, 0, 1, [], (), {}])
def test_validate_config_requires_boolean_trusted_local_artifacts_only(
    non_boolean: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["trusted_local_artifacts_only"] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


def test_validate_config_requires_trusted_local_artifacts_only(
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["trusted_local_artifacts_only"] = False

    with pytest.raises(ValueError, match="must be true"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_dictionary", [None, True, 1, "lifecycle", [], ()])
def test_validate_config_requires_artifact_lifecycle_dictionary(
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["lifecycle"] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("artifact_role", "final_refit"),
        ("training_scope", "train_plus_validation"),
        ("evaluation_evidence_scope", "heldout_test"),
        ("final_test_evidence_present", True),
    ],
)
def test_validate_config_locks_development_artifact_lifecycle(
    field_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["lifecycle"][field_name] = invalid_value

    with pytest.raises(ValueError, match="development-demo"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("profile", "field_name", "invalid_value"),
    [
        ("development_demo", "artifact_role", "final_refit"),
        ("final_refit_pending_test", "training_scope", "training_partition"),
        ("final_refit_pending_test", "final_test_evidence_present", True),
        ("final_evaluated", "evaluation_evidence_scope", "heldout_test"),
        ("final_evaluated", "final_test_evidence_present", False),
    ],
)
def test_validate_config_locks_artifact_lifecycle_profiles(
    profile: str,
    field_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["lifecycle_profiles"][profile][field_name] = (
        invalid_value
    )

    with pytest.raises(ValueError, match="lifecycle profiles.*locked"):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", MODEL_KEYS)
@pytest.mark.parametrize("non_dictionary", [None, True, 1, "compatibility", [], ()])
def test_validate_config_requires_artifact_compatibility_dictionary(
    model_key: str,
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"][model_key][
        "compatibility"
    ] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize("model_key", MODEL_KEYS[:-1])
@pytest.mark.parametrize(
    ("setting_name", "invalid_value"),
    [
        ("feature_schema_version", True),
        ("feature_schema_version", 1.0),
        ("feature_set_fingerprint_source", "features"),
        (
            "preprocessing_fingerprint_sources",
            ["image_preprocessing.shared", "image_preprocessing.cnn"],
        ),
        ("split_fingerprint_source", "data.split"),
        ("required_package_versions", ["python", "torch", "torchvision"]),
    ],
)
def test_validate_config_rejects_incompatible_classical_fingerprint_settings(
    model_key: str,
    setting_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    compatibility = valid_config["artifacts"]["registry"][model_key][
        "compatibility"
    ]
    compatibility[setting_name] = invalid_value

    with pytest.raises(ValueError, match="compatibility"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("model_key", "cross_wired_model_key"),
    [
        ("gaussian_naive_bayes", "random_forest"),
        ("random_forest", "svm"),
        ("svm", "gaussian_naive_bayes"),
    ],
)
def test_validate_config_rejects_cross_wired_classical_feature_fingerprint_source(
    model_key: str,
    cross_wired_model_key: str,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"][model_key]["compatibility"][
        "feature_set_fingerprint_source"
    ] = f"generated_features.{cross_wired_model_key}.feature_set_fingerprint"

    with pytest.raises(ValueError, match="compatibility"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("setting_name", "invalid_value"),
    [
        ("transform_fingerprint_sources", ["features"]),
        ("split_fingerprint_source", "data.split"),
        ("required_package_versions", ["python", "scikit-learn", "joblib"]),
    ],
)
def test_validate_config_rejects_incompatible_cnn_fingerprint_settings(
    setting_name: str,
    invalid_value: object,
    valid_config: dict,
) -> None:
    compatibility = valid_config["artifacts"]["registry"]["cnn"][
        "compatibility"
    ]
    compatibility[setting_name] = invalid_value

    with pytest.raises(ValueError, match="compatibility"):
        validate_config(valid_config)


def test_validate_config_rejects_classical_fingerprint_key_for_cnn(
    valid_config: dict,
) -> None:
    compatibility = valid_config["artifacts"]["registry"]["cnn"][
        "compatibility"
    ]
    compatibility["feature_set_fingerprint_source"] = 123

    with pytest.raises(
        ValueError,
        match="unknown key.*feature_set_fingerprint_source",
    ):
        validate_config(valid_config)


def test_validate_config_rejects_cnn_transform_key_for_classical_model(
    valid_config: dict,
) -> None:
    compatibility = valid_config["artifacts"]["registry"][
        "gaussian_naive_bayes"
    ]["compatibility"]
    compatibility["transform_fingerprint_sources"] = [
        "image_preprocessing.shared",
        "image_preprocessing.cnn",
    ]

    with pytest.raises(
        ValueError,
        match="unknown key.*transform_fingerprint_sources",
    ):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_backbones",
    [
        ["resnet50"],
        ["resnet50", "efficientnet_b0"],
        ["efficientnet_b0", "resnet50", "custom_backbone"],
        ["efficientnet_b0", "efficientnet_b0"],
        ["efficientnet_b0", True],
    ],
)
def test_validate_config_requires_exact_allowlisted_cnn_backbones(
    invalid_backbones: list[object],
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"]["cnn"][
        "allowed_backbones"
    ] = invalid_backbones

    with pytest.raises(ValueError, match="allowed backbones"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("model_key", "forbidden_key", "forbidden_value"),
    [
        ("cnn", "python_import", "malaria_detection.models.CNN"),
        ("cnn", "loader", "load_model"),
        ("gaussian_naive_bayes", "callable", "joblib.load"),
    ],
)
def test_validate_config_rejects_executable_artifact_loader_settings(
    model_key: str,
    forbidden_key: str,
    forbidden_value: str,
    valid_config: dict,
) -> None:
    valid_config["artifacts"]["registry"][model_key][forbidden_key] = (
        forbidden_value
    )

    with pytest.raises(ValueError, match=rf"unknown key.*{forbidden_key}"):
        validate_config(valid_config)


# ====================================
# DASHBOARD
# ====================================
EXPECTED_DASHBOARD_SELECTOR = {
    "selection_mode": "single",
    "model_keys": list(MODEL_KEYS),
    "load_behavior": "selected_model_only",
    "selection_change_behavior": "rerun_selected_model_only",
    "failure_behavior": "show_selected_model_error",
}
EXPECTED_MODEL_DETAILS_FIELDS = [
    "score_type",
    "decision_boundary",
    "artifact_role",
    "training_scope",
    "validation_recall",
    "validation_f1",
    "final_test_recall",
    "final_test_f1",
    "inference_latency",
    "configuration_identity",
    "uncalibrated_score_explanation",
]


def test_pipeline_config_declares_one_selected_model_dashboard_contract(
    valid_config: dict,
) -> None:
    dashboard = valid_config["dashboard"]

    assert dashboard["model_selector"] == EXPECTED_DASHBOARD_SELECTOR
    assert dashboard["score_label"] == "Model score"
    assert dashboard["model_details_fields"] == EXPECTED_MODEL_DETAILS_FIELDS
    assert dashboard["segmented_cell_requirement"] == (
        "Upload one segmented blood-cell image."
    )


@pytest.mark.parametrize("non_dictionary", [None, True, 1, "dashboard", [], ()])
def test_validate_config_requires_dashboard_dictionary(
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["dashboard"] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_dictionary", [None, True, 1, "selector", [], ()])
def test_validate_config_requires_dashboard_model_selector_dictionary(
    non_dictionary: object,
    valid_config: dict,
) -> None:
    valid_config["dashboard"]["model_selector"] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_list", [None, True, 1, "models", (), {}])
def test_validate_config_requires_dashboard_selector_model_key_list(
    non_list: object,
    valid_config: dict,
) -> None:
    valid_config["dashboard"]["model_selector"]["model_keys"] = non_list

    with pytest.raises(ValueError, match="list"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_order",
    [
        list(reversed(MODEL_KEYS)),
        list(MODEL_KEYS[:-1]),
        [*MODEL_KEYS, "logistic_regression"],
        [*MODEL_KEYS, MODEL_KEYS[-1]],
    ],
)
def test_validate_config_requires_exact_dashboard_model_order(
    invalid_order: list[str],
    valid_config: dict,
) -> None:
    valid_config["dashboard"]["model_selector"]["model_keys"] = invalid_order

    with pytest.raises(ValueError, match="model allowlist"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("setting_name", "invalid_value"),
    [
        ("selection_mode", "multiple"),
        ("load_behavior", "all_models"),
        ("selection_change_behavior", "rerun_all_models"),
        ("failure_behavior", "fallback_to_next_model"),
    ],
)
def test_validate_config_rejects_dashboard_multi_model_and_fallback_behaviors(
    setting_name: str,
    invalid_value: str,
    valid_config: dict,
) -> None:
    valid_config["dashboard"]["model_selector"][setting_name] = invalid_value

    with pytest.raises(ValueError, match="selector"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("setting_name", "invalid_value"),
    [
        ("score_label", "Confidence"),
        ("score_label", "Diagnostic probability"),
        ("score_label", "Probability"),
        ("segmented_cell_requirement", "Upload an image."),
    ],
)
def test_validate_config_requires_safe_dashboard_result_wording(
    setting_name: str,
    invalid_value: str,
    valid_config: dict,
) -> None:
    valid_config["dashboard"][setting_name] = invalid_value

    with pytest.raises(ValueError, match="Model score|segmented"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_fields",
    [
        EXPECTED_MODEL_DETAILS_FIELDS[:-1],
        list(reversed(EXPECTED_MODEL_DETAILS_FIELDS)),
        [*EXPECTED_MODEL_DETAILS_FIELDS, "artifact_path"],
        [*EXPECTED_MODEL_DETAILS_FIELDS, EXPECTED_MODEL_DETAILS_FIELDS[-1]],
    ],
)
def test_validate_config_requires_exact_expandable_model_detail_fields(
    invalid_fields: list[str],
    valid_config: dict,
) -> None:
    valid_config["dashboard"]["model_details_fields"] = invalid_fields

    with pytest.raises(ValueError, match="details"):
        validate_config(valid_config)


@pytest.mark.parametrize("non_list", [None, True, 1, "png", (), {}])
def test_validate_config_requires_dashboard_extensions_list(
    non_list: object,
    valid_config: dict,
) -> None:
    valid_config["dashboard"]["allowed_upload_extensions"] = non_list

    with pytest.raises(ValueError, match="list"):
        validate_config(valid_config)


@pytest.mark.parametrize("invalid_extension", [None, True, 1, [], {}])
def test_validate_config_requires_dashboard_extension_strings(
    invalid_extension: object,
    valid_config: dict,
) -> None:
    valid_config["dashboard"]["allowed_upload_extensions"][0] = invalid_extension

    with pytest.raises(ValueError, match="string"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_extensions",
    [
        ["png", "jpg"],
        ["png", "jpg", "jpeg", "gif"],
        ["png", "jpg", "jpg"],
        [".png", ".jpg", ".jpeg"],
    ],
)
def test_validate_config_requires_dashboard_extensions_to_match_dataset(
    invalid_extensions: list[str],
    valid_config: dict,
) -> None:
    valid_config["dashboard"]["allowed_upload_extensions"] = invalid_extensions

    with pytest.raises(ValueError, match="extensions"):
        validate_config(valid_config)


@pytest.mark.parametrize("invalid_value", [0, -1, None, True, "10", [], {}])
def test_validate_config_requires_positive_upload_size_limit(
    invalid_value: object,
    valid_config: dict,
) -> None:
    valid_config["dashboard"]["maximum_upload_size_mb"] = invalid_value

    with pytest.raises(ValueError, match="upload size"):
        validate_config(valid_config)


@pytest.mark.parametrize("setting_name", ["show_model_metrics", "show_inference_latency"])
@pytest.mark.parametrize("non_boolean", ["True", None, 0, 1, [], (), {}])
def test_validate_config_requires_boolean_dashboard_display_switches(
    setting_name: str,
    non_boolean: object,
    valid_config: dict,
) -> None:
    valid_config["dashboard"][setting_name] = non_boolean

    with pytest.raises(ValueError, match="boolean"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "invalid_disclaimer",
    [
        "",
        "   ",
        None,
        True,
        1,
        [],
        {},
        "For educational use only.",
        "This is a medical diagnosis.",
    ],
)
def test_validate_config_requires_non_diagnostic_dashboard_disclaimer(
    invalid_disclaimer: object,
    valid_config: dict,
) -> None:
    valid_config["dashboard"]["disclaimer"] = invalid_disclaimer

    with pytest.raises(ValueError, match="string|not a medical diagnosis"):
        validate_config(valid_config)


# ====================================
# STRUCTURAL AND ERROR ROBUSTNESS
# ====================================
TOP_LEVEL_CONFIG_KEYS = (
    "config_version",
    "project",
    "paths",
    "data",
    "image_preprocessing",
    "features",
    "cross_validation",
    "training",
    "models",
    "evaluation",
    "artifacts",
    "dashboard",
)


def _config_object_at_path(config: dict, path: tuple[str, ...]) -> dict:
    current = config
    for key in path:
        current = current[key]
    return current


@pytest.mark.parametrize("required_key", TOP_LEVEL_CONFIG_KEYS)
def test_validate_config_requires_every_top_level_key(
    required_key: str,
    valid_config: dict,
) -> None:
    del valid_config[required_key]

    with pytest.raises(ValueError, match=required_key):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("object_path", "required_key"),
    [
        (("project",), "environment"),
        (("paths",), "manifest_path"),
        (("data",), "supported_extensions"),
        (("data", "integrity_checks"), "checksum_algorithm"),
        (("data", "split"), "strategy"),
        (("image_preprocessing", "shared"), "output_color_mode"),
        (("image_preprocessing", "classical"), "width"),
        (("image_preprocessing", "cnn"), "normalization"),
        (("image_preprocessing", "cnn", "normalization"), "source"),
        (("features",), "order"),
        (("features", "hog"), "orientations"),
        (("features", "lbp_histogram"), "points"),
        (("features", "hsv_histogram"), "mode"),
        (("features", "cache"), "format"),
        (("cross_validation",), "data_scope"),
        (("cross_validation",), "folds"),
        (("training",), "refit_selected_candidate"),
        (("training", "quick_mode"), "enabled"),
        (("models", "gaussian_naive_bayes"), "baseline_pipeline"),
        (("models", "gaussian_naive_bayes", "baseline_pipeline"), "pca"),
        (("models", "gaussian_naive_bayes"), "search"),
        (("models", "gaussian_naive_bayes", "search"), "method"),
        (
            (
                "models",
                "gaussian_naive_bayes",
                "search",
                "selection_policy",
            ),
            "recall_window_absolute",
        ),
        (("models", "gaussian_naive_bayes"), "score"),
        (("models", "gaussian_naive_bayes", "score"), "type"),
        (("models", "gaussian_naive_bayes"), "display_name"),
        (("evaluation",), "final_test_evaluation_runs"),
        (("artifacts",), "registry"),
        (("artifacts", "registry", "gaussian_naive_bayes"), "compatibility"),
        (
            (
                "artifacts",
                "registry",
                "gaussian_naive_bayes",
                "compatibility",
            ),
            "feature_set_fingerprint_source",
        ),
        (("dashboard",), "model_selector"),
        (("dashboard", "model_selector"), "load_behavior"),
        (("dashboard",), "disclaimer"),
    ],
)
def test_validate_config_requires_representative_nested_keys(
    object_path: tuple[str, ...],
    required_key: str,
    valid_config: dict,
) -> None:
    config_object = _config_object_at_path(valid_config, object_path)
    del config_object[required_key]

    with pytest.raises(ValueError, match=required_key):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "non_object_json",
    [None, True, 1, "configuration", [], ["configuration"]],
)
def test_validate_config_rejects_non_object_top_level_json(
    non_object_json: object,
) -> None:
    with pytest.raises(ValueError, match="JSON object"):
        validate_config(non_object_json)


@pytest.mark.parametrize(
    "object_path",
    [
        ("project",),
        ("paths",),
        ("data",),
        ("data", "split"),
        ("data", "integrity_checks"),
        ("image_preprocessing",),
        ("image_preprocessing", "shared"),
        ("image_preprocessing", "classical"),
        ("image_preprocessing", "cnn"),
        ("image_preprocessing", "cnn", "normalization"),
        ("features",),
        ("features", "hog"),
        ("features", "lbp_histogram"),
        ("features", "hsv_histogram"),
        ("features", "cache"),
        ("cross_validation",),
        ("training",),
        ("training", "quick_mode"),
        ("models",),
        ("models", "gaussian_naive_bayes"),
        ("models", "gaussian_naive_bayes", "baseline_pipeline"),
        ("models", "gaussian_naive_bayes", "search"),
        (
            "models",
            "gaussian_naive_bayes",
            "search",
            "selection_policy",
        ),
        ("models", "gaussian_naive_bayes", "score"),
        ("evaluation",),
        ("artifacts",),
        ("artifacts", "registry"),
        ("artifacts", "registry", "gaussian_naive_bayes"),
        ("artifacts", "registry", "gaussian_naive_bayes", "compatibility"),
        ("dashboard",),
        ("dashboard", "model_selector"),
    ],
)
@pytest.mark.parametrize(
    "non_dictionary",
    [None, True, 1, "configuration", [], ()],
)
def test_validate_config_converts_malformed_nested_objects_to_value_errors(
    object_path: tuple[str, ...],
    non_dictionary: object,
    valid_config: dict,
) -> None:
    parent = _config_object_at_path(valid_config, object_path[:-1])
    parent[object_path[-1]] = non_dictionary

    with pytest.raises(ValueError, match="dictionary"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "list_path",
    [
        ("data", "supported_extensions"),
        ("features", "order"),
    ],
)
@pytest.mark.parametrize("non_list", [None, True, 1, "values", {}, ()])
def test_validate_config_checks_list_types_before_using_values(
    list_path: tuple[str, ...],
    non_list: object,
    valid_config: dict,
) -> None:
    parent = _config_object_at_path(valid_config, list_path[:-1])
    parent[list_path[-1]] = non_list

    with pytest.raises(ValueError, match="list"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "object_path",
    [
        (),
        ("project",),
        ("paths",),
        ("data",),
        ("data", "integrity_checks"),
        ("data", "split"),
        ("image_preprocessing",),
        ("image_preprocessing", "shared"),
        ("image_preprocessing", "classical"),
        ("image_preprocessing", "cnn"),
        ("image_preprocessing", "cnn", "normalization"),
        ("features",),
        ("features", "hog"),
        ("features", "lbp_histogram"),
        ("features", "hsv_histogram"),
        ("features", "cache"),
        ("cross_validation",),
        ("training",),
        ("training", "quick_mode"),
        ("models", "gaussian_naive_bayes"),
        ("models", "gaussian_naive_bayes", "baseline_pipeline"),
        ("models", "gaussian_naive_bayes", "search"),
        (
            "models",
            "gaussian_naive_bayes",
            "search",
            "selection_policy",
        ),
        ("models", "gaussian_naive_bayes", "score"),
        ("evaluation",),
        ("artifacts",),
        ("artifacts", "registry"),
        ("artifacts", "registry", "gaussian_naive_bayes"),
        ("artifacts", "registry", "gaussian_naive_bayes", "compatibility"),
        ("dashboard",),
        ("dashboard", "model_selector"),
    ],
)
def test_validate_config_rejects_unknown_non_model_keys(
    object_path: tuple[str, ...],
    valid_config: dict,
) -> None:
    config_object = _config_object_at_path(valid_config, object_path)
    config_object["unexpected_setting"] = "unexpected value"

    with pytest.raises(ValueError, match="unknown key"):
        validate_config(valid_config)
