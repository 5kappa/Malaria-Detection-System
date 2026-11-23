"""Load and validate the malaria-detection pipeline configuration."""

import json
from math import isclose, isfinite
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, TypeAlias, cast

ConfigObject: TypeAlias = dict[str, Any]
Number: TypeAlias = int | float


# GENERAL / VERSION
SUPPORTED_CONFIG_VERSION = 2
REQUIRED_TOP_LEVEL_KEYS = frozenset(
    {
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
    }
)


# PROJECT
ALLOWED_ENVIRONMENTS = frozenset({"local"})
ALLOWED_PYTHON_VERSIONS = frozenset({"3.11"})
REQUIRED_PROJECT_KEYS = frozenset(
    {
        "name",
        "environment",
        "python_version",
        "random_seed",
        "educational_use_only",
    }
)


# PATHS
PATHS_STRING_KEYS = {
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
}

EXPECTED_PATH_SUFFIXES = {
    "manifest_path": ".csv",
    "fold_assignments_path": ".csv",
    "fold_metadata_path": ".json",
    "feature_cache_path": ".npz",
    "feature_metadata_path": ".json",
    "classical_search_results_path": ".json",
}

DISALLOWED_RAW_DIR_SETTINGS = {
    "manifest_path",
    "fold_assignments_path",
    "fold_metadata_path",
    "feature_cache_path",
    "feature_metadata_path",
    "classical_search_results_path",
    "models_dir",
    "reports_dir",
    "figures_dir",
}
REQUIRED_PATH_KEYS = frozenset(PATHS_STRING_KEYS)


# DATA / INTEGRITY / SPLIT
SUPPORTED_IMAGE_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
    }
)

EXPECTED_CLASS_MAPPING = {
    "Uninfected": 0,
    "Parasitized": 1,
}

EXPECTED_POSITIVE_CONFIG = {
    "positive_class": "Parasitized",
    "positive_label": 1,
}

INTEGRITY_CHECK_BOOLEAN_KEYS = (
    "verify_decoding",
    "record_dimensions",
    "record_color_mode",
    "detect_exact_duplicates",
)

SUPPORTED_CHECKSUM_ALGORITHMS = frozenset({"sha256"})
EXPECTED_CORRUPT_FILE_ACTION = frozenset({"exclude_and_report"})
EXPECTED_UNEXPECTED_CLASS_ACTION = frozenset({"fail"})
ALLOWED_GROUP_STRATEGIES = frozenset({"grouped_stratified_holdout"})
ALLOWED_HOLDOUT_GROUP_KEYS = frozenset({"canonical_patient_id"})
ALLOWED_DUPLICATE_GROUP_KEYS = frozenset({"sha256"})
SUPPORTED_MANIFEST_SCHEMA_VERSION = 1
REQUIRED_DATA_KEYS = frozenset(
    {
        "expected_total_images",
        "expected_images_per_class",
        "class_mapping",
        "positive_class",
        "positive_label",
        "supported_extensions",
        "integrity_checks",
        "split",
    }
)
REQUIRED_CLASS_MAPPING_KEYS = frozenset(EXPECTED_CLASS_MAPPING)
REQUIRED_INTEGRITY_KEYS = frozenset(
    {
        *INTEGRITY_CHECK_BOOLEAN_KEYS,
        "checksum_algorithm",
        "corrupt_file_action",
        "unexpected_class_action",
    }
)
REQUIRED_SPLIT_KEYS = frozenset(
    {
        "strategy",
        "group_key",
        "duplicate_group_key",
        "train_fraction",
        "validation_fraction",
        "test_fraction",
        "shuffle",
        "random_seed",
    }
)


# IMAGE
POSITIVE_SHARED_IMAGE_INTEGER_KEYS = (
    "minimum_source_width",
    "minimum_source_height",
    "maximum_source_pixels",
)

BOOLEAN_SHARED_IMAGE_KEYS = (
    "exif_transpose",
    "reject_empty_files",
)

POSITIVE_SPATIAL_IMAGE_INTEGER_KEYS = ("width", "height")
EXPECTED_CLASSICAL_IMAGE_HEIGHT = 64
EXPECTED_CLASSICAL_IMAGE_WIDTH = 64
EXPECTED_CNN_IMAGE_HEIGHT = 128
EXPECTED_CNN_IMAGE_WIDTH = 128
EXPECTED_IMAGE_PADDING_COLOR = (0, 0, 0)
ALLOWED_CNN_NORMALIZATION_SOURCES = frozenset(
    {"torchvision_weight_normalization"}
)
EXPECTED_CNN_WEIGHT_IDENTIFIERS = {
    "efficientnet_b0": "EfficientNet_B0_Weights.IMAGENET1K_V1",
    "resnet50": "ResNet50_Weights.IMAGENET1K_V2",
}
EXPECTED_CNN_AUGMENTATION = {
    "enabled": True,
    "scope": "training_partition_only",
    "horizontal_flip_probability": 0.5,
    "vertical_flip_probability": 0.5,
    "rotation_degrees": [0, 90, 180, 270],
}
ALLOWED_IMAGE_OUTPUT_COLOR_MODES = frozenset({"RGB"})
ALLOWED_IMAGE_RESIZE_INTERPOLATION_METHODS = frozenset({"bilinear"})
ALLOWED_IMAGE_PADDING_MODES = frozenset({"center_square"})
REQUIRED_IMAGE_KEYS = frozenset({"shared", "classical", "cnn"})
REQUIRED_SHARED_IMAGE_KEYS = frozenset(
    {
        *POSITIVE_SHARED_IMAGE_INTEGER_KEYS,
        *BOOLEAN_SHARED_IMAGE_KEYS,
        "output_color_mode",
    }
)
REQUIRED_CLASSICAL_IMAGE_KEYS = frozenset(
    {
        *POSITIVE_SPATIAL_IMAGE_INTEGER_KEYS,
        "resize_interpolation",
        "preserve_aspect_ratio",
        "padding_mode",
        "padding_color",
    }
)
REQUIRED_CNN_IMAGE_KEYS = frozenset(
    {
        *REQUIRED_CLASSICAL_IMAGE_KEYS,
        "normalization",
        "augmentation",
    }
)
REQUIRED_CNN_NORMALIZATION_KEYS = frozenset(
    {"source", "weight_identifier_by_backbone"}
)


# FEATURES - HOG, LBP, HSV, CACHE
SUPPORTED_FEATURE_SCHEMA_VERSION = 1
SUPPORTED_FEATURE_CACHE_SCHEMA_VERSION = 1

EXPECTED_FEATURE_ORDER = (
    "hog",
    "lbp_histogram",
    "hsv_histogram",
)
EXPECTED_HOG_OUTPUT_VALUES = 1764
EXPECTED_LBP_OUTPUT_VALUES = 26
EXPECTED_HSV_OUTPUT_VALUES = 48
EXPECTED_HOG_ORIENTATIONS = 9
EXPECTED_HOG_PIXELS_PER_CELL = (8, 8)
EXPECTED_HOG_CELLS_PER_BLOCK = (2, 2)
EXPECTED_LBP_RADIUS = 3
EXPECTED_LBP_POINTS = 24
EXPECTED_HSV_BINS_PER_CHANNEL = (16, 16, 16)
EXPECTED_TOTAL_FEATURE_VALUES = (
    EXPECTED_HOG_OUTPUT_VALUES
    + EXPECTED_LBP_OUTPUT_VALUES
    + EXPECTED_HSV_OUTPUT_VALUES
)

ALLOWED_HOG_COLOR_INPUTS = frozenset({"grayscale"})
ALLOWED_HOG_BLOCK_NORMS = frozenset({"L2-Hys"})

ALLOWED_LBP_METHODS = frozenset({"uniform"})
ALLOWED_LBP_COLOR_INPUTS = frozenset({"grayscale"})
ALLOWED_LBP_NORMALIZATIONS = frozenset({"l1"})

ALLOWED_HSV_MODES = frozenset({"per_channel"})
ALLOWED_HSV_NORMALIZATIONS = frozenset({"l1"})
EXPECTED_HSV_CHANNEL_RANGES = (
    (0, 180),
    (0, 256),
    (0, 256),
)

REQUIRED_CACHE_KEYS = frozenset(
    {
        "enabled",
        "format",
        "compressed",
        "invalidate_on_config_change",
        "invalidate_on_manifest_change",
    }
)

ALLOWED_CACHE_FILE_FORMATS = frozenset({"npz"})
REQUIRED_FEATURE_KEYS = frozenset(
    {
        "schema_version",
        "total_values",
        "order",
        "validate_finite_values",
        "hog",
        "lbp_histogram",
        "hsv_histogram",
        "cache",
    }
)
REQUIRED_HOG_KEYS = frozenset(
    {
        "enabled",
        "color_input",
        "orientations",
        "pixels_per_cell",
        "cells_per_block",
        "block_norm",
        "transform_sqrt",
        "feature_vector",
        "output_values",
    }
)
REQUIRED_LBP_KEYS = frozenset(
    {
        "enabled",
        "color_input",
        "method",
        "radius",
        "points",
        "histogram_bins",
        "normalization",
        "exclude_black_background",
        "output_values",
    }
)
REQUIRED_HSV_KEYS = frozenset(
    {
        "enabled",
        "mode",
        "bins_per_channel",
        "channel_ranges",
        "normalization",
        "exclude_black_background",
        "output_values",
    }
)


# CROSS-VALIDATION / TRAINING
ALLOWED_CROSS_VALIDATION_STRATEGIES = frozenset({"StratifiedGroupKFold"})
ALLOWED_CROSS_VALIDATION_GROUP_KEYS = frozenset({"leakage_group_id"})
EXPECTED_CROSS_VALIDATION_DATA_SCOPE = "training_partition"
EXPECTED_CROSS_VALIDATION_FOLDS = 5
ALLOWED_PRIMARY_METRICS = frozenset({"recall"})
ALLOWED_SECONDARY_METRICS = frozenset({"f1"})
EXPECTED_REPORTED_METRICS = frozenset(
    {
        "recall",
        "precision",
        "f1",
        "accuracy",
        "balanced_accuracy",
        "specificity",
        "roc_auc",
    }
)

ALLOWED_TRAINING_ERROR_SCORES = frozenset({"raise"})
MAXIMUM_RANDOM_SEED = (2**32) - 1
REQUIRED_CROSS_VALIDATION_KEYS = frozenset(
    {
        "data_scope",
        "strategy",
        "group_key",
        "folds",
        "shuffle",
        "random_seed",
        "primary_metric",
        "secondary_metric",
        "positive_label",
        "reported_metrics",
    }
)
REQUIRED_TRAINING_KEYS = frozenset(
    {
        "refit_selected_candidate",
        "final_refit",
        "return_train_score",
        "n_jobs",
        "error_score",
        "quick_mode",
        "selection_benchmark",
        "cnn_hardware_feasibility",
    }
)
REQUIRED_QUICK_MODE_KEYS = frozenset({"enabled", "maximum_samples"})
EXPECTED_FINAL_REFIT = {
    "fit_scope": "train_plus_validation",
    "classical_candidates": {
        "gaussian_naive_bayes": "gaussian_naive_bayes-06",
        "random_forest": "random_forest-22",
        "svm": "svm-rbf-12",
    },
    "cnn": {
        "backbone": "efficientnet_b0",
        "random_seed": 42,
        "stage1_epochs": 7,
        "stage2_epochs": 20,
        "early_stopping": False,
        "augmentation_scope": "train_plus_validation",
        "epoch_count_source": "median_best_epochs_across_stability_seeds",
    },
}
EXPECTED_SELECTION_BENCHMARK = {
    "data_scope": "training_partition",
    "sample_count": 128,
    "warmup_rounds": 3,
    "measured_rounds": 20,
    "random_seed": 42,
    "latency_statistic": "mean_seconds_per_image",
    "serialization_format": "joblib",
    "serialization_compression": 3,
}
EXPECTED_CNN_HARDWARE_FEASIBILITY = {
    "data_scope": "training_partition",
    "backbones": ["efficientnet_b0", "resnet50"],
    "device_backend": "directml",
    "batch_size": 8,
    "warmup_batches": 1,
    "measured_batches": 3,
    "random_seed": 42,
}


# MODELS
EXPECTED_MODEL_DISPLAY_ORDER = (
    "gaussian_naive_bayes",
    "random_forest",
    "svm",
    "cnn",
)
ALLOWED_MODEL_KEYS = frozenset(EXPECTED_MODEL_DISPLAY_ORDER)
CLASSICAL_MODEL_KEYS = frozenset(
    {"gaussian_naive_bayes", "random_forest", "svm"}
)
REQUIRED_MODEL_CONFIG_KEYS = frozenset(
    {
        "display_name",
        "enabled",
        "score",
    }
)
REQUIRED_CLASSICAL_MODEL_CONFIG_KEYS = REQUIRED_MODEL_CONFIG_KEYS | {
    "baseline_pipeline",
    "search",
}
REQUIRED_CNN_MODEL_CONFIG_KEYS = REQUIRED_MODEL_CONFIG_KEYS | {
    "backbone",
    "pretrained_weight_identifier",
    "training_protocol",
}
EXPECTED_CNN_BACKBONE = "efficientnet_b0"
EXPECTED_CNN_PRETRAINED_WEIGHT_IDENTIFIER = (
    "EfficientNet_B0_Weights.IMAGENET1K_V1"
)
EXPECTED_CNN_TRAINING_PROTOCOL = {
    "objective": "bce_with_logits",
    "optimizer": "adamw",
    "weight_decay": 1e-4,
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
        "learning_rate": 1e-3,
        "trainable_scope": "classification_head",
    },
    "stage2": {
        "max_epochs": 20,
        "learning_rate": 1e-5,
        "trainable_scope": "final_feature_stage_and_head",
    },
}
REQUIRED_BASELINE_PIPELINE_KEYS = frozenset(
    {"scaling", "scaler_fit_scope", "pca"}
)
EXPECTED_CLASSICAL_PIPELINE_POLICIES = {
    "gaussian_naive_bayes": ("standard", "fold"),
    "random_forest": ("none", None),
    "svm": ("standard", "fold"),
}
REQUIRED_CLASSICAL_SEARCH_KEYS = frozenset(
    {
        "method",
        "candidate_count",
        "fold_source",
        "selection_policy",
        "parameter_space",
    }
)
REQUIRED_RANDOM_FOREST_SEARCH_KEYS = REQUIRED_CLASSICAL_SEARCH_KEYS | {
    "random_seed"
}
EXPECTED_CLASSICAL_SEARCH_METHODS = {
    "gaussian_naive_bayes": "exhaustive",
    "random_forest": "randomized",
    "svm": "exhaustive",
}
EXPECTED_CLASSICAL_SEARCH_CANDIDATE_COUNTS = {
    "gaussian_naive_bayes": 7,
    "random_forest": 30,
    "svm": 21,
}
EXPECTED_RANDOM_FOREST_SEARCH_SEED = 42
REQUIRED_CLASSICAL_SELECTION_POLICY_KEYS = frozenset(
    {
        "primary_metric",
        "primary_direction",
        "recall_window_absolute",
        "secondary_metric",
        "secondary_direction",
        "tertiary_metric",
        "tertiary_direction",
        "final_tie_breakers",
    }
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
EXPECTED_CLASSICAL_SELECTION_POLICIES = {
    "gaussian_naive_bayes": COMMON_CLASSICAL_SELECTION_POLICY
    | {
        "final_tie_breakers": [
            "lowest_mean_inference_latency",
            "smallest_serialized_artifact",
            "ascending_serialized_parameters",
        ]
    },
    "random_forest": COMMON_CLASSICAL_SELECTION_POLICY
    | {
        "final_tie_breakers": [
            "lowest_mean_inference_latency",
            "smallest_serialized_artifact",
            "ascending_serialized_parameters",
        ]
    },
    "svm": COMMON_CLASSICAL_SELECTION_POLICY
    | {
        "final_tie_breakers": [
            "prefer_linear_kernel",
            "ascending_serialized_parameters",
        ]
    },
}
EXPECTED_CLASSICAL_SEARCH_SPACES = {
    "gaussian_naive_bayes": {
        "var_smoothing": [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]
    },
    "random_forest": {
        "n_estimators": [200, 400, 600],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 5],
        "max_features": ["sqrt", "log2", None],
        "class_weight": [None, "balanced", "balanced_subsample"],
    },
    "svm": {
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
}
REQUIRED_MODEL_SCORE_KEYS = frozenset(
    {"type", "calibrated", "decision_rule", "decision_boundary"}
)
EXPECTED_MODEL_SCORE_CONTRACTS = {
    "gaussian_naive_bayes": (
        "positive_class_probability",
        "higher_class_score",
        None,
    ),
    "random_forest": (
        "positive_class_probability",
        "higher_class_score",
        None,
    ),
    "svm": ("decision_margin", "greater_than_or_equal", 0.0),
    "cnn": ("sigmoid_probability", "greater_than_or_equal", 0.5),
}


# EVALUATION
EVALUATION_BOOLEAN_KEYS = (
    "optimize_threshold_on_validation",
    "save_predictions",
    "save_confusion_matrix",
    "save_roc_curve",
    "save_model_comparison",
)

POSITIVE_EVALUATION_INTEGER_KEYS = (
    "latency_warmup_runs",
    "latency_measurement_runs",
)
REQUIRED_EVALUATION_KEYS = frozenset(
    {
        "classical_validation",
        "final_test_evaluation_runs",
        *POSITIVE_EVALUATION_INTEGER_KEYS,
        *EVALUATION_BOOLEAN_KEYS,
    }
)
REQUIRED_CLASSICAL_VALIDATION_KEYS = frozenset(
    {"fit_scope", "evaluation_scope", "selection_effect", "degeneracy_policy"}
)
EXPECTED_CLASSICAL_VALIDATION_VALUES = {
    "fit_scope": "training_partition",
    "evaluation_scope": "validation_partition_once",
    "selection_effect": "report_only_no_reselection",
}
REQUIRED_DEGENERACY_POLICY_KEYS = frozenset(
    {
        "one_class_prediction_status",
        "severe_positive_bias_specificity_below",
        "severe_positive_bias_predicted_positive_rate_above",
    }
)


# ARTIFACTS
SUPPORTED_ARTIFACT_SCHEMA_VERSION = 1
SUPPORTED_ARTIFACT_METADATA_SCHEMA_VERSION = 3
MINIMUM_JOBLIB_COMPRESSION = 0
MAXIMUM_JOBLIB_COMPRESSION = 9
EXPECTED_ARTIFACT_METADATA_FILENAME = "metadata.json"
EXPECTED_FINAL_ARTIFACT_SUBDIRECTORY = "final"
EXPECTED_CLASSICAL_ARTIFACT_FILENAME = "pipeline.joblib"
EXPECTED_CNN_ARTIFACT_FILENAME = "weights.pt"
EXPECTED_CLASSICAL_ARTIFACT_TYPE = "sklearn_pipeline_joblib"
EXPECTED_CNN_ARTIFACT_TYPE = "pytorch_state_dict_weights_only"
EXPECTED_CLASSICAL_ARTIFACT_FRAMEWORK = "scikit-learn"
EXPECTED_CNN_ARTIFACT_FRAMEWORK = "pytorch_torchvision"
EXPECTED_JOBLIB_COMPRESSION = 3
EXPECTED_CNN_BACKBONES = (EXPECTED_CNN_BACKBONE,)
EXPECTED_ARTIFACT_LIFECYCLE = {
    "artifact_role": "development_demo",
    "training_scope": "training_partition",
    "evaluation_evidence_scope": "validation_only",
    "final_test_evidence_present": False,
}
EXPECTED_ARTIFACT_LIFECYCLE_PROFILES = {
    "development_demo": EXPECTED_ARTIFACT_LIFECYCLE,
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
REQUIRED_ARTIFACT_LIFECYCLE_KEYS = frozenset(EXPECTED_ARTIFACT_LIFECYCLE)
EXPECTED_CLASSICAL_ARTIFACT_COMPATIBILITY = {
    "feature_schema_version": SUPPORTED_FEATURE_SCHEMA_VERSION,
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
EXPECTED_CLASSICAL_FEATURE_FINGERPRINT_SOURCES = {
    "gaussian_naive_bayes": (
        "generated_features.gaussian_naive_bayes.feature_set_fingerprint"
    ),
    "random_forest": "generated_features.random_forest.feature_set_fingerprint",
    "svm": "generated_features.svm.feature_set_fingerprint",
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
REQUIRED_ARTIFACT_KEYS = frozenset(
    {
        "schema_version",
        "metadata_filename",
        "final_artifact_subdirectory",
        "trusted_local_artifacts_only",
        "lifecycle",
        "lifecycle_profiles",
        "registry",
    }
)
REQUIRED_CLASSICAL_ARTIFACT_ENTRY_KEYS = frozenset(
    {
        "model_family",
        "artifact_type",
        "artifact_filename",
        "framework",
        "metadata_schema_version",
        "joblib_compression",
        "compatibility",
    }
)
REQUIRED_CNN_ARTIFACT_ENTRY_KEYS = frozenset(
    {
        "model_family",
        "artifact_type",
        "artifact_filename",
        "framework",
        "metadata_schema_version",
        "allowed_backbones",
        "compatibility",
    }
)
REQUIRED_CLASSICAL_ARTIFACT_COMPATIBILITY_KEYS = frozenset(
    {
        *EXPECTED_CLASSICAL_ARTIFACT_COMPATIBILITY,
        "feature_set_fingerprint_source",
    }
)
REQUIRED_CNN_ARTIFACT_COMPATIBILITY_KEYS = frozenset(
    EXPECTED_CNN_ARTIFACT_COMPATIBILITY
)


# DASHBOARD
DASHBOARD_DISPLAY_BOOLEAN_KEYS = (
    "show_model_metrics",
    "show_inference_latency",
)

NON_DIAGNOSTIC_DISCLAIMER_TEXT = "not a medical diagnosis"
EXPECTED_DASHBOARD_SCORE_LABEL = "Model score"
EXPECTED_SEGMENTED_CELL_REQUIREMENT = "Upload one segmented blood-cell image."
EXPECTED_DASHBOARD_SELECTOR = {
    "selection_mode": "single",
    "model_keys": list(EXPECTED_MODEL_DISPLAY_ORDER),
    "load_behavior": "selected_model_only",
    "selection_change_behavior": "rerun_selected_model_only",
    "failure_behavior": "show_selected_model_error",
}
REQUIRED_DASHBOARD_SELECTOR_KEYS = frozenset(EXPECTED_DASHBOARD_SELECTOR)
EXPECTED_MODEL_DETAILS_FIELDS = (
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
)
REQUIRED_DASHBOARD_KEYS = frozenset(
    {
        "model_selector",
        "allowed_upload_extensions",
        "maximum_upload_size_mb",
        "score_label",
        "model_details_fields",
        "segmented_cell_requirement",
        "disclaimer",
        *DASHBOARD_DISPLAY_BOOLEAN_KEYS,
    }
)


# SHARED VALIDATION HELPERS
def _validate_integer(value: object, name: str) -> int:
    """Require an integer while excluding booleans."""
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")

    return value


def _validate_positive_integer(value: object, name: str) -> int:
    """Require an integer greater than zero."""
    validated_value = _validate_integer(value, name)

    if validated_value <= 0:
        raise ValueError(f"{name} must be a positive integer")

    return validated_value


def _validate_positive_integer_pair(
    values: object,
    name: str,
) -> None:
    """Require a two-item list of positive integers."""
    validated_values = _validate_list(values, name)

    if len(validated_values) != 2:
        raise ValueError(f"{name} must be a pair of values")

    for item in validated_values:
        _validate_positive_integer(item, f"{name} value")


def _validate_finite_and_positive(value: object, name: str) -> Number:
    """Require a finite number greater than zero."""
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a number")

    if not isfinite(value):
        raise ValueError(f"{name} must be a finite value")

    if value <= 0:
        raise ValueError(f"{name} must be positive")

    return value


def _validate_string(value: object, name: str) -> str:
    """Require a non-blank string."""
    if type(value) is not str:
        raise ValueError(f"{name} must be a string.")

    if value == "" or value.strip() == "":
        raise ValueError(f"{name} must be a non-empty string.")

    return value


def _validate_string_and_set_membership(
    value: object,
    allowed_values: frozenset[str],
    name: str,
) -> str:
    """Require a non-blank string contained in an allowlist."""
    allowed_text = ", ".join(sorted(allowed_values))

    validated_value = _validate_string(value, name)

    if validated_value not in allowed_values:
        raise ValueError(
            f"Unexpected configuration for {name}. Allowed: {allowed_text}"
        )

    return validated_value


def _validate_boolean(value: object, name: str) -> bool:
    """Require an exact Boolean value."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")

    return value


def _validate_dictionary(value: object, name: str) -> ConfigObject:
    """Require and return a dictionary."""
    if type(value) is not dict:
        raise ValueError(f"{name} must be a dictionary")

    return cast(ConfigObject, value)


def _validate_configuration_object(
    value: object,
    required_keys: frozenset[str],
    name: str,
) -> ConfigObject:
    """Require and return a dictionary with exactly the expected keys."""
    config_object = _validate_dictionary(value, name)

    actual_keys = set(config_object)
    missing_keys = required_keys - actual_keys
    if missing_keys:
        missing_text = ", ".join(sorted(missing_keys))
        raise ValueError(f"{name} is missing required key(s): {missing_text}")

    unknown_keys = actual_keys - required_keys
    if unknown_keys:
        unknown_text = ", ".join(sorted(unknown_keys))
        raise ValueError(f"{name} contains unknown key(s): {unknown_text}")

    return config_object


def _validate_list(value: object, name: str) -> list[Any]:
    """Require and return a list."""
    if type(value) is not list:
        raise ValueError(f"{name} must be a list")

    return cast(list[Any], value)


def _validate_unique_values(values: list[object], name: str) -> None:
    """Require a list of hashable values without duplicates."""
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must not have duplicates")


def _values_match_with_exact_types(actual: object, expected: object) -> bool:
    """Compare nested JSON-like values without Python's numeric coercion."""
    if type(actual) is not type(expected):
        return False

    if type(expected) is dict:
        actual_dict = cast(dict[object, object], actual)
        expected_dict = cast(dict[object, object], expected)
        if actual_dict.keys() != expected_dict.keys():
            return False
        return all(
            _values_match_with_exact_types(actual_dict[key], expected_value)
            for key, expected_value in expected_dict.items()
        )

    if type(expected) is list:
        actual_list = cast(list[object], actual)
        expected_list = cast(list[object], expected)
        return len(actual_list) == len(expected_list) and all(
            _values_match_with_exact_types(actual_value, expected_value)
            for actual_value, expected_value in zip(actual_list, expected_list)
        )

    return actual == expected


def _validate_random_seed(value: object, name: str) -> int:
    """Require a random seed supported by NumPy and scikit-learn."""
    validated_value = _validate_integer(value, name)

    if validated_value < 0 or validated_value > MAXIMUM_RANDOM_SEED:
        raise ValueError(
            f"{name} must be between 0 and {MAXIMUM_RANDOM_SEED}"
        )

    return validated_value


# PROJECT
def _validate_project_config(project_config: object) -> None:
    """Validate project identity and runtime settings."""
    project_config = _validate_configuration_object(
        project_config,
        REQUIRED_PROJECT_KEYS,
        "Project configuration",
    )

    name = project_config["name"]
    environment = project_config["environment"]
    python_version = project_config["python_version"]
    random_seed = project_config["random_seed"]
    is_for_educational_use = project_config["educational_use_only"]

    _validate_string(name, "Project name")
    _validate_string_and_set_membership(
        environment,
        ALLOWED_ENVIRONMENTS,
        "Project environment",
    )
    _validate_string_and_set_membership(
        python_version,
        ALLOWED_PYTHON_VERSIONS,
        "Python version",
    )
    _validate_integer(random_seed, "Random seed")
    _validate_boolean(is_for_educational_use, "Educational use")

    if is_for_educational_use is not True:
        raise ValueError("\'Educational use only\' must be set to true")


# PATHS
def _validate_paths_config(paths_config: object) -> None:
    """Validate configured repository-relative paths."""
    paths_config = _validate_configuration_object(
        paths_config,
        REQUIRED_PATH_KEYS,
        "Paths configuration",
    )

    for key in PATHS_STRING_KEYS:
        _validate_string(paths_config[key], key)
        _validate_repository_relative_path(paths_config[key], key)

        key_path = PureWindowsPath(paths_config[key])
        if ".." in key_path.parts:
            raise ValueError(f"{key} has parent directory traversal")

    for key in DISALLOWED_RAW_DIR_SETTINGS:
        key_path = PureWindowsPath(paths_config[key])
        raw_dir = PureWindowsPath("data/raw")
        if key_path.is_relative_to(raw_dir):
            raise ValueError(
                f"Path setting '{key}' cannot be inside the raw data folder: "
                f"{key_path!r}"
            )

    for key, expected_suffix in EXPECTED_PATH_SUFFIXES.items():
        key_suffix = PureWindowsPath(paths_config[key]).suffix

        if key_suffix != expected_suffix:
            raise ValueError(
                f"{key} has an invalid suffix. Allowed: {expected_suffix}"
            )


def _validate_repository_relative_path(value: str, name: str) -> None:
    """Reject absolute paths in POSIX and Windows syntax."""
    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)

    if posix_path.is_absolute() or windows_path.anchor:
        raise ValueError(f"{name} must be repository-relative")


# DATA / INTEGRITY / SPLIT
def validate_split_fractions(
    train_fraction: object,
    validation_fraction: object,
    test_fraction: object,
) -> None:
    """Validate positive train, validation, and test fractions totaling one."""
    raw_fractions = (train_fraction, validation_fraction, test_fraction)

    if any(type(fraction) not in (float, int) for fraction in raw_fractions):
        raise ValueError("Each split fraction must be a number")

    fractions = cast(tuple[Number, Number, Number], raw_fractions)
    total = sum(fractions)

    if any(fraction <= 0 or fraction >= 1 for fraction in fractions):
        raise ValueError("Each split fraction must be between 0 and 1")

    if not isclose(total, 1.0):
        raise ValueError("Split fractions do not total to 1")


def _validate_integrity_config(integrity_config: object) -> None:
    """Validate dataset integrity and malformed-file policies."""
    integrity_config = _validate_configuration_object(
        integrity_config,
        REQUIRED_INTEGRITY_KEYS,
        "Data integrity configuration",
    )

    for boolean_check in INTEGRITY_CHECK_BOOLEAN_KEYS:
        _validate_boolean(integrity_config[boolean_check], boolean_check)

        if integrity_config[boolean_check] is not True:
            raise ValueError(f"{boolean_check} must be set to true")

    _validate_string_and_set_membership(
        integrity_config["checksum_algorithm"],
        SUPPORTED_CHECKSUM_ALGORITHMS,
        "Checksum algorithms",
    )

    _validate_string_and_set_membership(
        integrity_config["corrupt_file_action"],
        EXPECTED_CORRUPT_FILE_ACTION,
        "Corrupt file handling",
    )

    _validate_string_and_set_membership(
        integrity_config["unexpected_class_action"],
        EXPECTED_UNEXPECTED_CLASS_ACTION,
        "Unexpected class handling",
    )


def _validate_split_config(split_config: object) -> None:
    """Validate grouped holdout split settings."""
    split_config = _validate_configuration_object(
        split_config,
        REQUIRED_SPLIT_KEYS,
        "Data split configuration",
    )

    validate_split_fractions(
        split_config["train_fraction"],
        split_config["validation_fraction"],
        split_config["test_fraction"],
    )

    _validate_string_and_set_membership(
        split_config["strategy"],
        ALLOWED_GROUP_STRATEGIES,
        "Split strategy",
    )
    _validate_string_and_set_membership(
        split_config["group_key"],
        ALLOWED_HOLDOUT_GROUP_KEYS,
        "Split group key",
    )
    _validate_string_and_set_membership(
        split_config["duplicate_group_key"],
        ALLOWED_DUPLICATE_GROUP_KEYS,
        "Split duplicate group key",
    )

    _validate_boolean(split_config["shuffle"], "Shuffle")
    _validate_integer(split_config["random_seed"], "Random seed")


def _validate_data_config(data_config: object) -> None:
    """Validate dataset counts, labels, extensions, and nested policies."""
    data_config = _validate_configuration_object(
        data_config,
        REQUIRED_DATA_KEYS,
        "Data configuration",
    )

    total_images = data_config["expected_total_images"]
    image_count_per_class = data_config["expected_images_per_class"]
    class_mapping = data_config["class_mapping"]
    supported_extensions = data_config["supported_extensions"]

    positive_config = {
        "positive_class": data_config["positive_class"],
        "positive_label": data_config["positive_label"],
    }

    class_mapping = _validate_configuration_object(
        class_mapping,
        REQUIRED_CLASS_MAPPING_KEYS,
        "Class mapping",
    )

    class_count = len(class_mapping)

    _validate_positive_integer(total_images, "Total image count")
    _validate_positive_integer(image_count_per_class, "Number of images per class")

    if total_images != image_count_per_class * class_count:
        raise ValueError(
            "Number of images must be equal to per-class count times number of classes"
        )

    if not _values_match_with_exact_types(
        positive_config,
        EXPECTED_POSITIVE_CONFIG,
    ):
        raise ValueError("Unexpected positive configuration")

    supported_extensions = _validate_list(
        supported_extensions,
        "Supported extensions",
    )

    for extension in supported_extensions:
        _validate_string_and_set_membership(
            extension,
            SUPPORTED_IMAGE_EXTENSIONS,
            "Supported extension",
        )

    _validate_unique_values(supported_extensions, "Supported extensions")

    if set(supported_extensions) != SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError("List of supported extensions is incomplete")

    if not _values_match_with_exact_types(
        data_config["class_mapping"],
        EXPECTED_CLASS_MAPPING,
    ):
        raise ValueError("Class mapping must be Uninfected=0 and Parasitized=1")

    _validate_integrity_config(data_config["integrity_checks"])
    _validate_split_config(data_config["split"])


# IMAGE
def _validate_shared_image_config(shared_config: object) -> None:
    """Validate decoding and source-image limits shared by both model families."""
    shared_config = _validate_configuration_object(
        shared_config,
        REQUIRED_SHARED_IMAGE_KEYS,
        "Shared image preprocessing configuration",
    )

    for setting_key in POSITIVE_SHARED_IMAGE_INTEGER_KEYS:
        _validate_positive_integer(
            shared_config[setting_key],
            f"Shared image preprocessing {setting_key.replace('_', ' ')}",
        )

    for setting_key in BOOLEAN_SHARED_IMAGE_KEYS:
        _validate_boolean(
            shared_config[setting_key],
            f"Shared image preprocessing {setting_key.replace('_', ' ')}",
        )

    _validate_string_and_set_membership(
        shared_config["output_color_mode"],
        ALLOWED_IMAGE_OUTPUT_COLOR_MODES,
        "Shared image output color mode",
    )

    minimum_area = (
        shared_config["minimum_source_width"]
        * shared_config["minimum_source_height"]
    )
    if shared_config["maximum_source_pixels"] < minimum_area:
        raise ValueError(
            "Maximum source pixels must be greater than or equal to the minimum area"
        )


def _validate_spatial_image_config(
    spatial_config: ConfigObject,
    family_name: str,
    expected_width: int,
    expected_height: int,
    expected_preserve_aspect_ratio: bool,
) -> None:
    """Validate the spatial contract shared in shape by both model families."""
    for setting_key in POSITIVE_SPATIAL_IMAGE_INTEGER_KEYS:
        _validate_positive_integer(
            spatial_config[setting_key],
            f"{family_name} image preprocessing {setting_key}",
        )

    _validate_boolean(
        spatial_config["preserve_aspect_ratio"],
        f"{family_name} preserve aspect ratio",
    )
    if spatial_config["preserve_aspect_ratio"] is not expected_preserve_aspect_ratio:
        raise ValueError(
            f"{family_name} preserve aspect ratio must be "
            f"{str(expected_preserve_aspect_ratio).lower()}"
        )

    _validate_string_and_set_membership(
        spatial_config["resize_interpolation"],
        ALLOWED_IMAGE_RESIZE_INTERPOLATION_METHODS,
        f"{family_name} resize interpolation method",
    )

    if spatial_config["width"] != expected_width:
        raise ValueError(
            f"{family_name} image width must be equal to {expected_width}"
        )
    if spatial_config["height"] != expected_height:
        raise ValueError(
            f"{family_name} image height must be equal to {expected_height}"
        )


def _validate_classical_image_config(classical_config: object) -> None:
    """Validate the classical model-family image contract."""
    classical_config = _validate_configuration_object(
        classical_config,
        REQUIRED_CLASSICAL_IMAGE_KEYS,
        "Classical image preprocessing configuration",
    )
    _validate_spatial_image_config(
        classical_config,
        "Classical",
        EXPECTED_CLASSICAL_IMAGE_WIDTH,
        EXPECTED_CLASSICAL_IMAGE_HEIGHT,
        True,
    )
    _validate_padding_config(classical_config, "Classical")


def _validate_padding_config(
    spatial_config: ConfigObject,
    family_name: str,
) -> None:
    """Validate centered black square padding for one model family."""
    _validate_string_and_set_membership(
        spatial_config["padding_mode"],
        ALLOWED_IMAGE_PADDING_MODES,
        f"{family_name} padding mode",
    )

    padding_color = _validate_list(
        spatial_config["padding_color"],
        f"{family_name} padding color",
    )
    if len(padding_color) != 3:
        raise ValueError(f"{family_name} padding color must contain three RGB values")
    for channel in padding_color:
        _validate_integer(channel, f"{family_name} padding color channel")
    if tuple(padding_color) != EXPECTED_IMAGE_PADDING_COLOR:
        raise ValueError(
            f"{family_name} padding color must be black RGB [0, 0, 0]"
        )


def _validate_cnn_image_config(cnn_config: object) -> None:
    """Validate the CNN model-family image and pretrained-weight contract."""
    cnn_config = _validate_configuration_object(
        cnn_config,
        REQUIRED_CNN_IMAGE_KEYS,
        "CNN image preprocessing configuration",
    )
    _validate_spatial_image_config(
        cnn_config,
        "CNN",
        EXPECTED_CNN_IMAGE_WIDTH,
        EXPECTED_CNN_IMAGE_HEIGHT,
        True,
    )
    _validate_padding_config(cnn_config, "CNN")

    normalization_config = _validate_configuration_object(
        cnn_config["normalization"],
        REQUIRED_CNN_NORMALIZATION_KEYS,
        "CNN normalization configuration",
    )
    _validate_string_and_set_membership(
        normalization_config["source"],
        ALLOWED_CNN_NORMALIZATION_SOURCES,
        "CNN normalization source",
    )

    weight_identifiers = _validate_dictionary(
        normalization_config["weight_identifier_by_backbone"],
        "CNN weight identifier by backbone",
    )
    if weight_identifiers != EXPECTED_CNN_WEIGHT_IDENTIFIERS:
        raise ValueError(
            "CNN weight identifiers must exactly match the approved official "
            "Torchvision weights"
        )

    augmentation_config = _validate_dictionary(
        cnn_config["augmentation"],
        "CNN augmentation configuration",
    )
    if not _values_match_with_exact_types(
        augmentation_config,
        EXPECTED_CNN_AUGMENTATION,
    ):
        raise ValueError(
            "CNN augmentation configuration does not match the locked "
            "training-only protocol"
        )


def _validate_image_config(image_config: object) -> None:
    """Validate shared, classical, and CNN image-preprocessing contracts."""
    image_config = _validate_configuration_object(
        image_config,
        REQUIRED_IMAGE_KEYS,
        "Image preprocessing configuration",
    )
    _validate_shared_image_config(image_config["shared"])
    _validate_classical_image_config(image_config["classical"])
    _validate_cnn_image_config(image_config["cnn"])


# FEATURES - HOG, LBP, HSV, CACHE
def _validate_hog_geometry(
    pixels_per_cell: list[int],
    cells_per_block: list[int],
    image_width: int,
    image_height: int,
) -> None:
    """Ensure a HOG block fits inside the configured image dimensions."""
    cell_height, cell_width = pixels_per_cell
    block_height_in_cells, block_width_in_cells = cells_per_block

    block_width_in_pixels = cell_width * block_width_in_cells
    block_height_in_pixels = cell_height * block_height_in_cells

    if block_width_in_pixels > image_width:
        raise ValueError("Invalid horizontal hog geometry")

    if block_height_in_pixels > image_height:
        raise ValueError("Invalid vertical hog geometry")


def _validate_hog_config(hog_config: object) -> None:
    """Validate HOG feature settings."""
    hog_config = _validate_configuration_object(
        hog_config,
        REQUIRED_HOG_KEYS,
        "HOG configuration",
    )

    hog_orientations = hog_config["orientations"]
    hog_pixels_per_cell = hog_config["pixels_per_cell"]
    hog_cells_per_block = hog_config["cells_per_block"]
    hog_color_input = hog_config["color_input"]
    hog_block_norm = hog_config["block_norm"]
    hog_transform_sqrt = hog_config["transform_sqrt"]
    hog_feature_vector = hog_config["feature_vector"]
    hog_output_values = hog_config["output_values"]

    _validate_positive_integer(hog_orientations, "HOG orientations")
    _validate_positive_integer_pair(hog_pixels_per_cell, "HOG pixels per cell")
    _validate_positive_integer_pair(hog_cells_per_block, "HOG cells per block")

    if hog_orientations != EXPECTED_HOG_ORIENTATIONS:
        raise ValueError(
            f"HOG orientations must be {EXPECTED_HOG_ORIENTATIONS}"
        )
    _validate_string_and_set_membership(
        hog_color_input,
        ALLOWED_HOG_COLOR_INPUTS,
        "HOG color input",
    )
    _validate_string_and_set_membership(
        hog_block_norm,
        ALLOWED_HOG_BLOCK_NORMS,
        "HOG block norm",
    )
    _validate_boolean(hog_transform_sqrt, "HOG transform sqrt")
    _validate_boolean(hog_feature_vector, "HOG feature vector")

    if hog_transform_sqrt is not True:
        raise ValueError("HOG transform sqrt must be set to true")

    if hog_feature_vector is not True:
        raise ValueError("HOG feature vector must be set to true")

    _validate_positive_integer(hog_output_values, "HOG output values")
    if hog_output_values != EXPECTED_HOG_OUTPUT_VALUES:
        raise ValueError(
            f"HOG output values must be {EXPECTED_HOG_OUTPUT_VALUES}"
        )


def _validate_lbp_config(lbp_config: object) -> None:
    """Validate local binary pattern feature settings."""
    lbp_config = _validate_configuration_object(
        lbp_config,
        REQUIRED_LBP_KEYS,
        "LBP configuration",
    )

    lbp_points = lbp_config["points"]
    lbp_bins = lbp_config["histogram_bins"]
    lbp_radius = lbp_config["radius"]
    lbp_method = lbp_config["method"]
    lbp_color_input = lbp_config["color_input"]
    lbp_normalization = lbp_config["normalization"]
    lbp_excludes_black_background = lbp_config["exclude_black_background"]
    lbp_output_values = lbp_config["output_values"]

    _validate_positive_integer(lbp_bins, "LBP histogram bins")
    _validate_positive_integer(lbp_points, "LBP histogram points")
    _validate_finite_and_positive(lbp_radius, "LBP histogram radius")

    if lbp_bins != lbp_points + 2:
        raise ValueError("LBP histogram bins must be equal to points + 2")

    if lbp_points != EXPECTED_LBP_POINTS:
        raise ValueError(f"LBP histogram points must be {EXPECTED_LBP_POINTS}")
    if lbp_radius != EXPECTED_LBP_RADIUS:
        raise ValueError(f"LBP histogram radius must be {EXPECTED_LBP_RADIUS}")

    _validate_string_and_set_membership(
        lbp_method,
        ALLOWED_LBP_METHODS,
        "LBP method",
    )
    _validate_string_and_set_membership(
        lbp_color_input,
        ALLOWED_LBP_COLOR_INPUTS,
        "LBP color input",
    )
    _validate_string_and_set_membership(
        lbp_normalization,
        ALLOWED_LBP_NORMALIZATIONS,
        "LBP normalization",
    )
    _validate_boolean(
        lbp_excludes_black_background,
        "Exclude black background for LBP",
    )
    if lbp_excludes_black_background is not True:
        raise ValueError("Exclude black background for LBP must be true")
    _validate_positive_integer(lbp_output_values, "LBP output values")
    if lbp_output_values != EXPECTED_LBP_OUTPUT_VALUES:
        raise ValueError(
            f"LBP output values must be {EXPECTED_LBP_OUTPUT_VALUES}"
        )


def _validate_hsv_config(hsv_config: object) -> None:
    """Validate HSV histogram feature settings."""
    hsv_config = _validate_configuration_object(
        hsv_config,
        REQUIRED_HSV_KEYS,
        "HSV configuration",
    )

    hsv_mode = hsv_config["mode"]
    hsv_bins_per_channel = hsv_config["bins_per_channel"]
    hsv_normalization = hsv_config["normalization"]
    hsv_channel_ranges = hsv_config["channel_ranges"]
    hsv_excludes_black_background = hsv_config["exclude_black_background"]
    hsv_output_values = hsv_config["output_values"]

    _validate_string_and_set_membership(
        hsv_mode,
        ALLOWED_HSV_MODES,
        "HSV mode",
    )
    _validate_string_and_set_membership(
        hsv_normalization,
        ALLOWED_HSV_NORMALIZATIONS,
        "HSV normalization",
    )

    if type(hsv_bins_per_channel) is not list:
        raise ValueError("HSV bins per channel must be a list")

    if len(hsv_bins_per_channel) != 3:
        raise ValueError("HSV bins per channel requires three values")

    for value in hsv_bins_per_channel:
        if type(value) is not int:
            raise ValueError("HSV bins per channel must have integer values")

        if value <= 0:
            raise ValueError("HSV bins per channel must have positive values")

    if tuple(hsv_bins_per_channel) != EXPECTED_HSV_BINS_PER_CHANNEL:
        raise ValueError(
            f"HSV bins per channel must be {EXPECTED_HSV_BINS_PER_CHANNEL}"
        )

    if type(hsv_channel_ranges) is not list:
        raise ValueError("HSV channel ranges must be a list")

    if len(hsv_channel_ranges) != 3:
        raise ValueError("HSV channel ranges must have three pairs")

    for channel_range in hsv_channel_ranges:
        if type(channel_range) is not list:
            raise ValueError("Each HSV channel range must be a list")

        if len(channel_range) != 2:
            raise ValueError("HSV channel ranges must have three pairs")

        for bound in channel_range:
            if type(bound) not in (int, float):
                raise ValueError("HSV channel ranges must be numeric")

            if not isfinite(bound):
                raise ValueError("HSV channel ranges must be finite")

        lower, upper = channel_range

        if lower >= upper:
            raise ValueError(
                "Each HSV channel range must have a lower bound below its upper bound"
            )

    actual_channel_ranges = tuple(
        tuple(channel_range) for channel_range in hsv_channel_ranges
    )

    if actual_channel_ranges != EXPECTED_HSV_CHANNEL_RANGES:
        raise ValueError("Unexpected HSV channel ranges configuration")

    _validate_boolean(
        hsv_excludes_black_background,
        "Exclude black background for HSV",
    )
    if hsv_excludes_black_background is not True:
        raise ValueError("Exclude black background for HSV must be true")

    _validate_positive_integer(hsv_output_values, "HSV output values")
    if hsv_output_values != EXPECTED_HSV_OUTPUT_VALUES:
        raise ValueError(
            f"HSV output values must be {EXPECTED_HSV_OUTPUT_VALUES}"
        )


def _validate_feature_cache_config(feature_cache_config: object) -> None:
    """Validate feature-cache format and invalidation settings."""
    feature_cache_config = _validate_configuration_object(
        feature_cache_config,
        REQUIRED_CACHE_KEYS,
        "Feature cache configuration",
    )

    cache_enabled = feature_cache_config["enabled"]
    cache_compressed = feature_cache_config["compressed"]
    cache_file_format = feature_cache_config["format"]
    cache_config_change_invalidation = feature_cache_config[
        "invalidate_on_config_change"
    ]
    cache_manifest_change_invalidation = feature_cache_config[
        "invalidate_on_manifest_change"
    ]

    _validate_boolean(cache_enabled, "Cache enabled setting")
    _validate_boolean(cache_compressed, "Cache compressed setting")
    _validate_string_and_set_membership(
        cache_file_format,
        ALLOWED_CACHE_FILE_FORMATS,
        "Cache file format",
    )

    if cache_config_change_invalidation is not True:
        raise ValueError("Invalidate on config change must be set to true")

    if cache_manifest_change_invalidation is not True:
        raise ValueError("Invalidate on manifest change must be set to true")


def _validate_features_config(features_config: object) -> None:
    """Validate feature order, extractors, and cache settings."""
    features_config = _validate_configuration_object(
        features_config,
        REQUIRED_FEATURE_KEYS,
        "Features configuration",
    )

    feature_order = features_config["order"]
    feature_order = _validate_list(feature_order, "Feature order")
    actual_feature_order = tuple(feature_order)
    feature_schema_version = features_config["schema_version"]
    total_feature_values = features_config["total_values"]
    finite_value_validation = features_config["validate_finite_values"]

    if actual_feature_order != EXPECTED_FEATURE_ORDER:
        raise ValueError("Unexpected feature order")

    _validate_positive_integer(feature_schema_version, "Feature schema version")

    if feature_schema_version != SUPPORTED_FEATURE_SCHEMA_VERSION:
        raise ValueError("Feature schema version is not supported")

    _validate_positive_integer(total_feature_values, "Total feature values")
    if total_feature_values != EXPECTED_TOTAL_FEATURE_VALUES:
        raise ValueError(
            f"Total feature values must be {EXPECTED_TOTAL_FEATURE_VALUES}"
        )

    _validate_hog_config(features_config["hog"])
    _validate_lbp_config(features_config["lbp_histogram"])
    _validate_hsv_config(features_config["hsv_histogram"])

    for feature in EXPECTED_FEATURE_ORDER:
        if features_config[feature]["enabled"] is not True:
            raise ValueError(f"{feature} is not enabled")

    _validate_boolean(finite_value_validation, "Finite value validation")

    if finite_value_validation is not True:
        raise ValueError("Finite value validation must be true")

    _validate_feature_cache_config(features_config["cache"])


# CROSS-VALIDATION / TRAINING
def _validate_cross_validation_config(cross_validation_config: object) -> None:
    """Validate cross-validation strategy and scoring settings."""
    cross_validation_config = _validate_configuration_object(
        cross_validation_config,
        REQUIRED_CROSS_VALIDATION_KEYS,
        "Cross-validation configuration",
    )

    data_scope = cross_validation_config["data_scope"]
    strategy = cross_validation_config["strategy"]
    group_key = cross_validation_config["group_key"]
    folds = cross_validation_config["folds"]
    shuffle = cross_validation_config["shuffle"]
    random_seed = cross_validation_config["random_seed"]
    primary_metric = cross_validation_config["primary_metric"]
    secondary_metric = cross_validation_config["secondary_metric"]
    positive_label = cross_validation_config["positive_label"]
    reported_metrics = cross_validation_config["reported_metrics"]

    _validate_string(data_scope, "Cross-validation data scope")
    if data_scope != EXPECTED_CROSS_VALIDATION_DATA_SCOPE:
        raise ValueError(
            "Cross-validation data scope must be "
            f"{EXPECTED_CROSS_VALIDATION_DATA_SCOPE}"
        )

    _validate_string_and_set_membership(
        strategy,
        ALLOWED_CROSS_VALIDATION_STRATEGIES,
        "Cross-validation strategy",
    )
    _validate_string_and_set_membership(
        group_key,
        ALLOWED_CROSS_VALIDATION_GROUP_KEYS,
        "Cross-validation group key",
    )

    _validate_integer(folds, "Cross-validation folds")
    if folds != EXPECTED_CROSS_VALIDATION_FOLDS:
        raise ValueError(
            f"Cross-validation folds must be {EXPECTED_CROSS_VALIDATION_FOLDS}"
        )

    _validate_boolean(shuffle, "Cross-validation shuffle")
    if shuffle is not True:
        raise ValueError("Cross-validation shuffle must be true")
    _validate_random_seed(random_seed, "Cross-validation random seed")

    _validate_string_and_set_membership(
        primary_metric,
        ALLOWED_PRIMARY_METRICS,
        "Cross-validation primary metric",
    )
    _validate_string_and_set_membership(
        secondary_metric,
        ALLOWED_SECONDARY_METRICS,
        "Cross-validation secondary metric",
    )

    _validate_integer(positive_label, "Cross-validation positive label")
    if positive_label != 1:
        raise ValueError("Cross-validation positive label must be 1")

    reported_metrics = _validate_list(
        reported_metrics,
        "Cross-validation reported metrics",
    )
    for metric in reported_metrics:
        _validate_string(metric, "Cross-validation reported metric")

    _validate_unique_values(
        reported_metrics, "Cross-validation reported metrics"
    )

    if set(reported_metrics) != EXPECTED_REPORTED_METRICS:
        raise ValueError(
            "Cross-validation reported metrics must exactly match the expected set"
        )


def _validate_training_config(
    training_config: object,
) -> None:
    """Validate shared parallelism, scoring, and quick-mode settings."""
    training_config = _validate_configuration_object(
        training_config,
        REQUIRED_TRAINING_KEYS,
        "Training configuration",
    )

    refit_selected_candidate = training_config["refit_selected_candidate"]
    final_refit = training_config["final_refit"]
    return_train_score = training_config["return_train_score"]
    n_jobs = training_config["n_jobs"]
    error_score = training_config["error_score"]
    quick_mode_config = training_config["quick_mode"]
    selection_benchmark = training_config["selection_benchmark"]
    cnn_hardware_feasibility = training_config["cnn_hardware_feasibility"]
    _validate_boolean(
        refit_selected_candidate,
        "Training refit selected candidate",
    )
    if refit_selected_candidate is not True:
        raise ValueError("Training refit selected candidate must be true")

    final_refit = _validate_dictionary(
        final_refit,
        "Training final refit",
    )
    if not _values_match_with_exact_types(final_refit, EXPECTED_FINAL_REFIT):
        raise ValueError("Training final refit does not match the locked protocol")

    _validate_boolean(return_train_score, "Training return train score")

    _validate_integer(n_jobs, "Training n_jobs")
    if n_jobs < -1 or n_jobs == 0:
        raise ValueError("Training n_jobs must be -1 or a positive integer")

    _validate_string_and_set_membership(
        error_score,
        ALLOWED_TRAINING_ERROR_SCORES,
        "Training error score",
    )

    quick_mode_config = _validate_configuration_object(
        quick_mode_config,
        REQUIRED_QUICK_MODE_KEYS,
        "Training quick mode",
    )
    _validate_boolean(
        quick_mode_config["enabled"],
        "Training quick mode enabled",
    )
    _validate_positive_integer(
        quick_mode_config["maximum_samples"],
        "Training quick mode maximum samples",
    )
    selection_benchmark = _validate_dictionary(
        selection_benchmark,
        "Training selection benchmark",
    )
    if not _values_match_with_exact_types(
        selection_benchmark,
        EXPECTED_SELECTION_BENCHMARK,
    ):
        raise ValueError(
            "Training selection benchmark does not match the locked protocol"
        )
    cnn_hardware_feasibility = _validate_dictionary(
        cnn_hardware_feasibility,
        "CNN hardware feasibility",
    )
    if not _values_match_with_exact_types(
        cnn_hardware_feasibility,
        EXPECTED_CNN_HARDWARE_FEASIBILITY,
    ):
        raise ValueError(
            "CNN hardware feasibility does not match the locked measured protocol"
        )


# MODELS
def _validate_model_score_config(model_key: str, score_config: object) -> None:
    """Validate native score semantics and the frozen baseline decision rule."""
    name = f"Model {model_key} score"
    score_config = _validate_configuration_object(
        score_config,
        REQUIRED_MODEL_SCORE_KEYS,
        name,
    )

    score_type = score_config["type"]
    calibrated = score_config["calibrated"]
    decision_rule = score_config["decision_rule"]
    decision_boundary = score_config["decision_boundary"]
    expected_type, expected_rule, expected_boundary = (
        EXPECTED_MODEL_SCORE_CONTRACTS[model_key]
    )

    _validate_string(score_type, f"{name} type")
    if score_type != expected_type:
        raise ValueError(f"{name} type must be {expected_type}")

    _validate_boolean(calibrated, f"{name} calibrated")
    if calibrated is not False:
        raise ValueError(f"{name} calibrated must be false")

    _validate_string(decision_rule, f"{name} decision rule")
    if decision_rule != expected_rule:
        raise ValueError(f"{name} decision rule must be {expected_rule}")

    if expected_boundary is None:
        if decision_boundary is not None:
            raise ValueError(f"{name} decision boundary must be null")
        return

    if type(decision_boundary) not in (int, float):
        raise ValueError(f"{name} decision boundary must be a number")
    if not isfinite(decision_boundary):
        raise ValueError(f"{name} decision boundary must be finite")
    if decision_boundary != expected_boundary:
        raise ValueError(
            f"{name} decision boundary must be {expected_boundary}"
        )


def _validate_classical_search_config(
    model_key: str,
    search_config: object,
) -> None:
    """Validate one locked classical search against the shared fold contract."""
    name = f"Model {model_key} search"
    required_keys = (
        REQUIRED_RANDOM_FOREST_SEARCH_KEYS
        if model_key == "random_forest"
        else REQUIRED_CLASSICAL_SEARCH_KEYS
    )
    search_config = _validate_configuration_object(
        search_config,
        frozenset(required_keys),
        name,
    )

    method = search_config["method"]
    candidate_count = search_config["candidate_count"]
    fold_source = search_config["fold_source"]
    selection_policy = search_config["selection_policy"]
    parameter_space = search_config["parameter_space"]

    _validate_string(method, f"{name} method")
    expected_method = EXPECTED_CLASSICAL_SEARCH_METHODS[model_key]
    if method != expected_method:
        raise ValueError(f"{name} method must be {expected_method}")

    _validate_positive_integer(candidate_count, f"{name} candidate count")
    expected_candidate_count = EXPECTED_CLASSICAL_SEARCH_CANDIDATE_COUNTS[
        model_key
    ]
    if candidate_count != expected_candidate_count:
        raise ValueError(
            f"{name} candidate count must be {expected_candidate_count}"
        )

    _validate_string(fold_source, f"{name} fold source")
    if fold_source != "cross_validation":
        raise ValueError(f"{name} fold source must be cross_validation")

    selection_policy = _validate_configuration_object(
        selection_policy,
        REQUIRED_CLASSICAL_SELECTION_POLICY_KEYS,
        f"{name} selection policy",
    )
    if not _values_match_with_exact_types(
        selection_policy,
        EXPECTED_CLASSICAL_SELECTION_POLICIES[model_key],
    ):
        raise ValueError(f"{name} selection policy does not match the locked policy")

    parameter_space = _validate_dictionary(
        parameter_space,
        f"{name} parameter space",
    )
    if not _values_match_with_exact_types(
        parameter_space,
        EXPECTED_CLASSICAL_SEARCH_SPACES[model_key],
    ):
        raise ValueError(f"{name} parameter space does not match the locked search")

    if model_key == "random_forest":
        random_seed = _validate_random_seed(
            search_config["random_seed"],
            f"{name} random seed",
        )
        if random_seed != EXPECTED_RANDOM_FOREST_SEARCH_SEED:
            raise ValueError(
                "Random Forest search random seed must be "
                f"{EXPECTED_RANDOM_FOREST_SEARCH_SEED}"
            )


def _validate_model_config_shell(model_key: str, model_config: object) -> None:
    """Validate the shared identity fields for one approved model family."""
    name = f"Model {model_key}"
    required_keys = (
        REQUIRED_CLASSICAL_MODEL_CONFIG_KEYS
        if model_key in CLASSICAL_MODEL_KEYS
        else REQUIRED_CNN_MODEL_CONFIG_KEYS
    )
    model_config = _validate_configuration_object(
        model_config,
        frozenset(required_keys),
        name,
    )

    display_name = model_config["display_name"]
    enabled = model_config["enabled"]

    _validate_string(display_name, f"{name} display name")

    _validate_boolean(enabled, f"{name} enabled")
    if enabled is not True:
        raise ValueError(f"{name} must be enabled")

    _validate_model_score_config(model_key, model_config["score"])

    if model_key not in CLASSICAL_MODEL_KEYS:
        backbone = _validate_string(
            model_config["backbone"],
            f"{name} backbone",
        )
        if backbone != EXPECTED_CNN_BACKBONE:
            raise ValueError(
                f"{name} backbone must be {EXPECTED_CNN_BACKBONE}"
            )

        weight_identifier = _validate_string(
            model_config["pretrained_weight_identifier"],
            f"{name} pretrained weight identifier",
        )
        if weight_identifier != EXPECTED_CNN_PRETRAINED_WEIGHT_IDENTIFIER:
            raise ValueError(
                f"{name} pretrained weight identifier must be "
                f"{EXPECTED_CNN_PRETRAINED_WEIGHT_IDENTIFIER}"
            )
        training_protocol = _validate_dictionary(
            model_config["training_protocol"],
            f"{name} training protocol",
        )
        if not _values_match_with_exact_types(
            training_protocol,
            EXPECTED_CNN_TRAINING_PROTOCOL,
        ):
            raise ValueError(
                f"{name} training protocol does not match the locked protocol"
            )
        return

    pipeline_config = _validate_configuration_object(
        model_config["baseline_pipeline"],
        REQUIRED_BASELINE_PIPELINE_KEYS,
        f"{name} baseline pipeline",
    )
    scaling = pipeline_config["scaling"]
    scaler_fit_scope = pipeline_config["scaler_fit_scope"]
    pca_enabled = pipeline_config["pca"]
    expected_scaling, expected_fit_scope = EXPECTED_CLASSICAL_PIPELINE_POLICIES[
        model_key
    ]

    _validate_string(scaling, f"{name} baseline scaling")
    if scaling != expected_scaling:
        raise ValueError(
            f"{name} baseline scaling must be {expected_scaling}"
        )

    if expected_fit_scope is None:
        if scaler_fit_scope is not None:
            raise ValueError(f"{name} scaler fit scope must be null")
    else:
        _validate_string(scaler_fit_scope, f"{name} scaler fit scope")
        if scaler_fit_scope != expected_fit_scope:
            raise ValueError(
                f"{name} scaler fit scope must be {expected_fit_scope}"
            )

    _validate_boolean(pca_enabled, f"{name} baseline PCA")
    if pca_enabled is not False:
        raise ValueError(f"{name} baseline PCA must be false")

    _validate_classical_search_config(model_key, model_config["search"])


def _validate_models_config(models_config: object) -> None:
    """Validate the model allowlist and each model configuration shell."""
    models_config = _validate_dictionary(models_config, "Models configuration")
    model_keys = set(models_config)

    if model_keys != ALLOWED_MODEL_KEYS:
        raise ValueError("Configured models must exactly match the model allowlist")

    for model_key in ALLOWED_MODEL_KEYS:
        _validate_model_config_shell(model_key, models_config[model_key])


# EVALUATION
def _validate_evaluation_config(evaluation_config: object) -> None:
    """Validate timing and saved-evaluation settings."""
    evaluation_config = _validate_configuration_object(
        evaluation_config,
        REQUIRED_EVALUATION_KEYS,
        "Evaluation configuration",
    )

    final_test_runs = evaluation_config["final_test_evaluation_runs"]
    _validate_positive_integer(final_test_runs, "Final test evaluation runs")
    if final_test_runs != 1:
        raise ValueError("Final test evaluation runs must equal 1")

    for setting_key in POSITIVE_EVALUATION_INTEGER_KEYS:
        _validate_positive_integer(
            evaluation_config[setting_key],
            f"Evaluation {setting_key.replace('_', ' ')}",
        )

    for setting_key in EVALUATION_BOOLEAN_KEYS:
        _validate_boolean(
            evaluation_config[setting_key],
            f"Evaluation {setting_key.replace('_', ' ')}",
        )

    if evaluation_config["optimize_threshold_on_validation"] is not False:
        raise ValueError("Threshold optimization on validation must be false")

    classical_validation = _validate_configuration_object(
        evaluation_config["classical_validation"],
        REQUIRED_CLASSICAL_VALIDATION_KEYS,
        "Classical validation configuration",
    )
    for setting_key, expected_value in EXPECTED_CLASSICAL_VALIDATION_VALUES.items():
        _validate_string(
            classical_validation[setting_key],
            f"Classical validation {setting_key.replace('_', ' ')}",
        )
        if classical_validation[setting_key] != expected_value:
            raise ValueError(
                f"Classical validation {setting_key.replace('_', ' ')} must be "
                f"{expected_value}"
            )

    degeneracy_policy = _validate_configuration_object(
        classical_validation["degeneracy_policy"],
        REQUIRED_DEGENERACY_POLICY_KEYS,
        "Classical validation degeneracy policy",
    )
    if degeneracy_policy["one_class_prediction_status"] != "degenerate":
        raise ValueError(
            "Classical validation one-class prediction status must be degenerate"
        )
    for setting_key in (
        "severe_positive_bias_specificity_below",
        "severe_positive_bias_predicted_positive_rate_above",
    ):
        value = degeneracy_policy[setting_key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0.0 < value < 1.0
        ):
            raise ValueError(
                f"Classical validation {setting_key.replace('_', ' ')} must be "
                "strictly between 0 and 1"
            )


# ARTIFACTS
def _validate_safe_artifact_filename(
    filename: object,
    expected_suffix: str,
    name: str,
) -> None:
    """Require a safe artifact basename with the expected suffix."""
    _validate_string(filename, name)

    posix_path = PurePosixPath(filename)
    windows_path = PureWindowsPath(filename)
    invalid_windows_characters = frozenset('<>:"/\\|?*\0')

    if posix_path.name != filename or windows_path.name != filename:
        raise ValueError(f"{name} must be a safe basename")

    if filename in {".", ".."} or windows_path.is_reserved():
        raise ValueError(f"{name} must be a safe basename")

    if filename.endswith((" ", ".")):
        raise ValueError(f"{name} must be a safe basename")

    if any(character in invalid_windows_characters for character in filename):
        raise ValueError(f"{name} must be a safe basename")

    if posix_path.suffix != expected_suffix:
        raise ValueError(f"{name} must use the {expected_suffix} suffix")


def _validate_artifacts_config(artifacts_config: object) -> None:
    """Validate trusted artifact routing and compatibility contracts."""
    artifacts_config = _validate_configuration_object(
        artifacts_config,
        REQUIRED_ARTIFACT_KEYS,
        "Artifacts configuration",
    )
    artifacts_schema_version = artifacts_config["schema_version"]

    _validate_positive_integer(artifacts_schema_version, "Artifacts schema version")

    if artifacts_schema_version != SUPPORTED_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("Artifacts schema version is not supported")

    _validate_safe_artifact_filename(
        artifacts_config["metadata_filename"],
        ".json",
        "Artifact metadata filename",
    )
    if artifacts_config["metadata_filename"] != EXPECTED_ARTIFACT_METADATA_FILENAME:
        raise ValueError(
            "Artifact metadata filename must be "
            f"{EXPECTED_ARTIFACT_METADATA_FILENAME}"
        )

    final_artifact_subdirectory = _validate_string(
        artifacts_config["final_artifact_subdirectory"],
        "Final artifact subdirectory",
    )
    _validate_repository_relative_path(
        final_artifact_subdirectory,
        "Final artifact subdirectory",
    )
    if final_artifact_subdirectory != EXPECTED_FINAL_ARTIFACT_SUBDIRECTORY:
        raise ValueError(
            "Final artifact subdirectory must be "
            f"{EXPECTED_FINAL_ARTIFACT_SUBDIRECTORY}"
        )

    _validate_boolean(
        artifacts_config["trusted_local_artifacts_only"],
        "Artifact trusted local artifacts only",
    )

    if artifacts_config["trusted_local_artifacts_only"] is not True:
        raise ValueError("Trusted local artifacts only must be true")

    lifecycle = _validate_configuration_object(
        artifacts_config["lifecycle"],
        REQUIRED_ARTIFACT_LIFECYCLE_KEYS,
        "Artifact lifecycle",
    )
    if not _values_match_with_exact_types(lifecycle, EXPECTED_ARTIFACT_LIFECYCLE):
        raise ValueError(
            "Artifact lifecycle must identify development-demo artifacts fitted "
            "on the training partition with validation-only evidence"
        )

    lifecycle_profiles = _validate_dictionary(
        artifacts_config["lifecycle_profiles"],
        "Artifact lifecycle profiles",
    )
    if not _values_match_with_exact_types(
        lifecycle_profiles,
        EXPECTED_ARTIFACT_LIFECYCLE_PROFILES,
    ):
        raise ValueError(
            "Artifact lifecycle profiles do not match the locked development, "
            "pending-test, and final-evaluated contracts"
        )
    if lifecycle != lifecycle_profiles["development_demo"]:
        raise ValueError("Active artifact lifecycle must match development_demo")

    registry = _validate_dictionary(
        artifacts_config["registry"],
        "Artifact registry",
    )
    registry_keys = set(registry)
    missing_model_keys = ALLOWED_MODEL_KEYS - registry_keys
    if missing_model_keys:
        missing_text = ", ".join(sorted(missing_model_keys))
        raise ValueError(
            "Artifact registry is missing required key(s) from the artifact "
            f"registry allowlist: {missing_text}"
        )
    unknown_model_keys = registry_keys - ALLOWED_MODEL_KEYS
    if unknown_model_keys:
        unknown_text = ", ".join(sorted(unknown_model_keys))
        raise ValueError(
            "Artifact registry contains unknown key(s) outside the artifact registry "
            f"allowlist: {unknown_text}"
        )

    for model_key in EXPECTED_MODEL_DISPLAY_ORDER:
        _validate_artifact_registry_entry(model_key, registry[model_key])


def _validate_artifact_registry_entry(model_key: str, entry: object) -> None:
    """Validate one fixed, non-executable trusted artifact registry entry."""
    name = f"Artifact registry {model_key}"
    is_classical = model_key in CLASSICAL_MODEL_KEYS
    required_keys = (
        REQUIRED_CLASSICAL_ARTIFACT_ENTRY_KEYS
        if is_classical
        else REQUIRED_CNN_ARTIFACT_ENTRY_KEYS
    )
    entry = _validate_configuration_object(entry, required_keys, name)

    expected_family = "classical" if is_classical else "cnn"
    expected_type = (
        EXPECTED_CLASSICAL_ARTIFACT_TYPE
        if is_classical
        else EXPECTED_CNN_ARTIFACT_TYPE
    )
    expected_filename = (
        EXPECTED_CLASSICAL_ARTIFACT_FILENAME
        if is_classical
        else EXPECTED_CNN_ARTIFACT_FILENAME
    )
    expected_framework = (
        EXPECTED_CLASSICAL_ARTIFACT_FRAMEWORK
        if is_classical
        else EXPECTED_CNN_ARTIFACT_FRAMEWORK
    )

    _validate_string(entry["model_family"], f"{name} model family")
    if entry["model_family"] != expected_family:
        raise ValueError(f"{name} model family must be {expected_family}")

    _validate_string(entry["artifact_type"], f"{name} artifact type")
    if entry["artifact_type"] != expected_type:
        raise ValueError(f"{name} artifact type must be {expected_type}")

    expected_suffix = ".joblib" if is_classical else ".pt"
    _validate_safe_artifact_filename(
        entry["artifact_filename"],
        expected_suffix,
        f"{name} artifact filename",
    )
    if entry["artifact_filename"] != expected_filename:
        raise ValueError(f"{name} artifact filename must be {expected_filename}")

    _validate_string(entry["framework"], f"{name} framework")
    if entry["framework"] != expected_framework:
        raise ValueError(f"{name} framework must be {expected_framework}")

    metadata_schema_version = _validate_positive_integer(
        entry["metadata_schema_version"],
        f"{name} metadata schema version",
    )
    if metadata_schema_version != SUPPORTED_ARTIFACT_METADATA_SCHEMA_VERSION:
        raise ValueError(f"{name} metadata schema version is not supported")

    if is_classical:
        _validate_classical_artifact_entry(model_key, name, entry)
    else:
        _validate_cnn_artifact_entry(name, entry)


def _validate_classical_artifact_entry(
    model_key: str,
    name: str,
    entry: ConfigObject,
) -> None:
    """Validate the fixed joblib and classical-fingerprint contract."""
    compression = _validate_integer(
        entry["joblib_compression"],
        f"{name} joblib compression",
    )
    if compression < MINIMUM_JOBLIB_COMPRESSION or compression > MAXIMUM_JOBLIB_COMPRESSION:
        raise ValueError(
            f"{name} joblib compression must be between "
            f"{MINIMUM_JOBLIB_COMPRESSION} and {MAXIMUM_JOBLIB_COMPRESSION}"
        )
    if compression != EXPECTED_JOBLIB_COMPRESSION:
        raise ValueError(
            f"{name} joblib compression must be {EXPECTED_JOBLIB_COMPRESSION}"
        )

    compatibility = _validate_configuration_object(
        entry["compatibility"],
        REQUIRED_CLASSICAL_ARTIFACT_COMPATIBILITY_KEYS,
        f"{name} compatibility",
    )
    expected_compatibility = {
        **EXPECTED_CLASSICAL_ARTIFACT_COMPATIBILITY,
        "feature_set_fingerprint_source": (
            EXPECTED_CLASSICAL_FEATURE_FINGERPRINT_SOURCES[model_key]
        ),
    }
    if not _values_match_with_exact_types(compatibility, expected_compatibility):
        raise ValueError(f"{name} compatibility does not match the classical contract")


def _validate_cnn_artifact_entry(name: str, entry: ConfigObject) -> None:
    """Validate weights-only CNN routing and transform compatibility."""
    allowed_backbones = _validate_list(
        entry["allowed_backbones"],
        f"{name} allowed backbones",
    )
    if tuple(allowed_backbones) != EXPECTED_CNN_BACKBONES:
        raise ValueError(
            f"{name} allowed backbones must exactly match the approved backbones"
        )
    if any(type(backbone) is not str for backbone in allowed_backbones):
        raise ValueError(f"{name} allowed backbones must contain strings")

    compatibility = _validate_configuration_object(
        entry["compatibility"],
        REQUIRED_CNN_ARTIFACT_COMPATIBILITY_KEYS,
        f"{name} compatibility",
    )
    if not _values_match_with_exact_types(
        compatibility,
        EXPECTED_CNN_ARTIFACT_COMPATIBILITY,
    ):
        raise ValueError(f"{name} compatibility does not match the CNN contract")


# DASHBOARD
def _validate_dashboard_config(
    dashboard_config: object,
    dataset_extensions: list[object],
) -> None:
    """Validate dashboard ordering, uploads, display, and disclaimer settings."""
    dashboard_config = _validate_configuration_object(
        dashboard_config,
        REQUIRED_DASHBOARD_KEYS,
        "Dashboard configuration",
    )

    selector = _validate_configuration_object(
        dashboard_config["model_selector"],
        REQUIRED_DASHBOARD_SELECTOR_KEYS,
        "Dashboard model selector",
    )
    selector_model_keys = _validate_list(
        selector["model_keys"],
        "Dashboard model selector model keys",
    )
    for model_key in selector_model_keys:
        _validate_string(model_key, "Dashboard model selector model key")

    if tuple(selector_model_keys) != EXPECTED_MODEL_DISPLAY_ORDER:
        raise ValueError(
            "Dashboard model selector model keys must exactly match the model "
            "allowlist"
        )

    if not _values_match_with_exact_types(selector, EXPECTED_DASHBOARD_SELECTOR):
        raise ValueError(
            "Dashboard model selector does not match the one-model selection "
            "contract"
        )

    upload_extensions = dashboard_config["allowed_upload_extensions"]
    upload_extensions = _validate_list(
        upload_extensions,
        "Dashboard upload extensions",
    )
    for extension in upload_extensions:
        _validate_string(extension, "Dashboard upload extension")
    _validate_unique_values(upload_extensions, "Dashboard upload extensions")

    expected_upload_extensions = {
        extension.removeprefix(".") for extension in dataset_extensions
    }
    if set(upload_extensions) != expected_upload_extensions:
        raise ValueError(
            "Dashboard upload extensions must agree with dataset extensions"
        )

    _validate_positive_integer(
        dashboard_config["maximum_upload_size_mb"],
        "Dashboard maximum upload size MB",
    )

    for setting_key in DASHBOARD_DISPLAY_BOOLEAN_KEYS:
        _validate_boolean(
            dashboard_config[setting_key],
            f"Dashboard {setting_key.replace('_', ' ')}",
        )

    score_label = _validate_string(
        dashboard_config["score_label"],
        "Dashboard score label",
    )
    if score_label != EXPECTED_DASHBOARD_SCORE_LABEL:
        raise ValueError(
            "Dashboard score label must be the generic term "
            f"{EXPECTED_DASHBOARD_SCORE_LABEL}"
        )

    model_details_fields = _validate_list(
        dashboard_config["model_details_fields"],
        "Dashboard model details fields",
    )
    for field in model_details_fields:
        _validate_string(field, "Dashboard model details field")
    if tuple(model_details_fields) != EXPECTED_MODEL_DETAILS_FIELDS:
        raise ValueError(
            "Dashboard model details fields must exactly match the required "
            "details contract"
        )

    segmented_cell_requirement = _validate_string(
        dashboard_config["segmented_cell_requirement"],
        "Dashboard segmented cell requirement",
    )
    if segmented_cell_requirement != EXPECTED_SEGMENTED_CELL_REQUIREMENT:
        raise ValueError(
            "Dashboard segmented cell requirement must state that the upload is "
            "one segmented blood-cell image"
        )

    disclaimer = dashboard_config["disclaimer"]
    _validate_string(disclaimer, "Dashboard disclaimer")
    if NON_DIAGNOSTIC_DISCLAIMER_TEXT not in disclaimer.casefold():
        raise ValueError(
            "Dashboard disclaimer must explicitly state that output is not a "
            "medical diagnosis"
        )


# CROSS-SECTION INVARIANTS
def _validate_cross_section_invariants(config: ConfigObject) -> None:
    """Validate relationships that span otherwise independent sections."""
    _validate_hog_geometry(
        pixels_per_cell=config["features"]["hog"]["pixels_per_cell"],
        cells_per_block=config["features"]["hog"]["cells_per_block"],
        image_height=config["image_preprocessing"]["classical"]["height"],
        image_width=config["image_preprocessing"]["classical"]["width"],
    )

    hog_pixels_per_cell = tuple(
        config["features"]["hog"]["pixels_per_cell"]
    )
    if hog_pixels_per_cell != EXPECTED_HOG_PIXELS_PER_CELL:
        raise ValueError(
            f"HOG pixels per cell must be {EXPECTED_HOG_PIXELS_PER_CELL}"
        )

    hog_cells_per_block = tuple(
        config["features"]["hog"]["cells_per_block"]
    )
    if hog_cells_per_block != EXPECTED_HOG_CELLS_PER_BLOCK:
        raise ValueError(
            f"HOG cells per block must be {EXPECTED_HOG_CELLS_PER_BLOCK}"
        )

    checksum = config["data"]["integrity_checks"]["checksum_algorithm"]
    duplicate_group_key = config["data"]["split"]["duplicate_group_key"]

    if checksum != duplicate_group_key:
        raise ValueError("Checksum algorithm must match duplicate group key")

    if config["project"]["random_seed"] != config["data"]["split"]["random_seed"]:
        raise ValueError("Split seed must match project seed")

    if (
        config["project"]["random_seed"]
        != config["cross_validation"]["random_seed"]
    ):
        raise ValueError("Cross-validation seed must match project seed")

    if (
        config["project"]["random_seed"]
        != config["models"]["random_forest"]["search"]["random_seed"]
    ):
        raise ValueError(
            "Random Forest search random seed must match project seed"
        )


# PUBLIC API
def _validate_config_version(value: object) -> None:
    """Validate the top-level configuration schema version."""
    config_version = _validate_integer(value, "Configuration version")

    if config_version != SUPPORTED_CONFIG_VERSION:
        raise ValueError("Unsupported configuration version")


def validate_config(config: object) -> None:
    """Validate the complete pipeline configuration in dependency order."""
    if type(config) is not dict:
        raise ValueError("Top-level configuration must be a JSON object")

    validated_config = _validate_configuration_object(
        config,
        REQUIRED_TOP_LEVEL_KEYS,
        "Top-level configuration",
    )

    try:
        _validate_config_version(validated_config["config_version"])
        _validate_project_config(validated_config["project"])
        _validate_paths_config(validated_config["paths"])
        _validate_data_config(validated_config["data"])
        _validate_image_config(validated_config["image_preprocessing"])
        _validate_features_config(validated_config["features"])
        _validate_cross_validation_config(validated_config["cross_validation"])
        _validate_training_config(validated_config["training"])
        _validate_models_config(validated_config["models"])
        _validate_evaluation_config(validated_config["evaluation"])
        _validate_artifacts_config(validated_config["artifacts"])
        _validate_dashboard_config(
            validated_config["dashboard"],
            validated_config["data"]["supported_extensions"],
        )
        _validate_cross_section_invariants(validated_config)

    except KeyError as error:
        raise ValueError(
            f"Missing required configuration key: {error.args[0]}"
        ) from error


def load_config(config_path: str | Path) -> ConfigObject:
    """Load a JSON configuration file and validate it before returning it."""
    path = Path(config_path)

    with path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    validate_config(config)

    return cast(ConfigObject, config)
