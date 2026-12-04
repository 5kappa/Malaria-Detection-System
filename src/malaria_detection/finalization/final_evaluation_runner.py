"""Develop the final-evaluation preflight while keeping test data sealed."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import torch

from malaria_detection.artifacts import (
    DatasetIdentity,
    configured_artifact_paths,
    load_authenticated_artifact_metadata,
)
from malaria_detection.config import validate_config
from malaria_detection.finalization import final_evaluation as evaluation
from malaria_detection.finalization.final_refit import FinalRefitPlan
from malaria_detection.finalization.final_refit_checkpoint import (
    completed_final_cnn_artifact_sha256,
)
from malaria_detection.finalization.final_refit_runner import (
    _sha256_file,
    _source_code_fingerprint,
    _verify_completed_cnn_artifact,
)
from malaria_detection.reporting.environment_report import (
    TRACKED_PACKAGES,
    build_environment_report,
)

MODEL_ORDER = evaluation.MODEL_ORDER


def run_final_evaluation_preflight(
    project_root: Path,
    config_path: Path,
    *,
    _allow_existing_outputs: bool = False,
) -> dict[str, object]:
    """Check final artifact identities; remaining input authentication is pending."""
    resolved_root = project_root.resolve()
    progress_path = (
        resolved_root / "reports/experiments/phase10_final_refit_progress.json"
    ).resolve()
    if not progress_path.is_relative_to(resolved_root):
        raise ValueError("Final-refit progress path escapes the project root")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    if not isinstance(progress, dict):
        raise TypeError("Final-refit progress ledger must be a dictionary")
    completed_final_cnn_artifact_sha256(progress)

    resolved_config = (
        config_path if config_path.is_absolute() else resolved_root / config_path
    ).resolve()
    if not resolved_config.is_relative_to(resolved_root):
        raise ValueError("Config path escapes the project root")
    identity = progress.get("identity")
    if not isinstance(identity, dict):
        raise TypeError("Final-refit progress identity must be a dictionary")
    expected_config_sha256 = identity.get("config_sha256")
    config_bytes = resolved_config.read_bytes()
    actual_config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    if not isinstance(expected_config_sha256, str) or not hmac.compare_digest(
        actual_config_sha256, expected_config_sha256
    ):
        raise ValueError("Config checksum does not match the completed ledger")
    config = json.loads(config_bytes)
    validate_config(config)
    cnn_paths = configured_artifact_paths(
        "cnn", config, resolved_root, lifecycle_profile="final_refit_pending_test"
    )
    _verify_completed_cnn_artifact(progress, cnn_paths.artifact)

    contract_path = (
        resolved_root / "reports/experiments/phase10_final_evaluation_contract.json"
    ).resolve()
    if not contract_path.is_relative_to(resolved_root):
        raise ValueError("Evaluation contract path escapes the project root")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if not isinstance(contract, dict) or contract.get("schema_version") != 1:
        raise ValueError("Evaluation contract schema is unsupported")
    if contract.get("status") != "prepared_pending_authorization":
        raise ValueError("Evaluation contract is not prepared for authorization")
    if contract.get("protocol") != evaluation.PROTOCOL:
        raise ValueError(
            "Evaluation protocol differs from the implemented frozen rules"
        )
    if contract.get("config_sha256") != actual_config_sha256:
        raise ValueError("Config checksum does not match evaluation contract")
    if contract.get("refit_ledger_sha256") != _sha256_file(progress_path):
        raise ValueError("Refit ledger checksum does not match evaluation contract")
    if progress.get("schema_version") != 1 or any(
        progress.get(field) is not None
        for field in (
            "active_checkpoint_path",
            "active_checkpoint_sha256",
            "active_progress",
        )
    ):
        raise ValueError("Completed refit ledger has invalid schema or active progress")
    final_cnn = config["training"]["final_refit"]["cnn"]
    expected_cnn_identity = {
        "backbone": final_cnn["backbone"],
        "random_seed": final_cnn["random_seed"],
        "stage1_epochs": final_cnn["stage1_epochs"],
        "stage2_epochs": final_cnn["stage2_epochs"],
    }
    if any(identity.get(key) != value for key, value in expected_cnn_identity.items()):
        raise ValueError(
            "Refit ledger CNN protocol disagrees with frozen configuration"
        )
    plan_record = contract["final_refit_plan"]
    if not isinstance(plan_record, dict):
        raise TypeError("Evaluation contract refit plan must be a dictionary")
    plan = FinalRefitPlan(fit_rows=(), **plan_record)
    for count in (
        plan.training_record_count,
        plan.validation_record_count,
        plan.test_record_count,
        plan.excluded_record_count,
    ):
        if type(count) is not int or count < 0:
            raise ValueError("Evaluation contract counts must be non-negative integers")
    if (
        min(
            plan.training_record_count,
            plan.validation_record_count,
            plan.test_record_count,
        )
        == 0
    ):
        raise ValueError("Evaluation contract requires train, validation and test rows")
    if (
        sum(
            (
                plan.training_record_count,
                plan.validation_record_count,
                plan.test_record_count,
                plan.excluded_record_count,
            )
        )
        != config["data"]["expected_total_images"]
    ):
        raise ValueError(
            "Evaluation partition counts disagree with configured dataset total"
        )
    for field, expected in (
        ("manifest_fingerprint", contract["manifest_fingerprint"]),
        ("split_fingerprint", contract["split_fingerprint"]),
        ("fit_ids_sha256", plan.fit_ids_sha256),
    ):
        if identity.get(field) != expected:
            raise ValueError(f"Evaluation contract {field} disagrees with refit ledger")
    dataset_identity = DatasetIdentity(
        contract["manifest_fingerprint"], contract["split_fingerprint"]
    )
    artifact_pairs = contract.get("artifact_pairs")
    if not isinstance(artifact_pairs, dict) or set(artifact_pairs) != set(MODEL_ORDER):
        raise ValueError("Evaluation contract must pin exactly four artifact pairs")
    for model_key in MODEL_ORDER:
        paths = configured_artifact_paths(
            model_key,
            config,
            resolved_root,
            lifecycle_profile="final_refit_pending_test",
        )
        pins = artifact_pairs[model_key]
        if not isinstance(pins, dict) or set(pins) != {
            "artifact_sha256",
            "metadata_sha256",
        }:
            raise ValueError(f"Evaluation contract pins are incomplete for {model_key}")
        for kind, path in (("artifact", paths.artifact), ("metadata", paths.metadata)):
            expected_sha256 = pins[f"{kind}_sha256"]
            if not isinstance(expected_sha256, str) or not hmac.compare_digest(
                _sha256_file(path), expected_sha256
            ):
                raise ValueError(
                    f"Final {model_key} {kind} checksum does not match evaluation contract"
                )
        load_authenticated_artifact_metadata(
            model_key,
            config,
            paths,
            expected_dataset_identity=dataset_identity,
            lifecycle_profile="final_refit_pending_test",
            expected_final_refit_plan=plan,
        )

    manifest_path = (resolved_root / config["paths"]["manifest_path"]).resolve()
    raw_root = (resolved_root / config["paths"]["raw_images_dir"]).resolve()
    if not manifest_path.is_relative_to(resolved_root) or not raw_root.is_relative_to(
        resolved_root
    ):
        raise ValueError("Dataset paths escape the project root")
    if not manifest_path.is_file() or not raw_root.is_dir():
        raise FileNotFoundError(
            "Final evaluation manifest or raw image directory is missing"
        )
    sidecar_path = manifest_path.with_suffix(".json").resolve()
    if not sidecar_path.is_relative_to(resolved_root):
        raise ValueError("Manifest metadata path escapes the project root")
    sidecar_bytes = sidecar_path.read_bytes()
    if hashlib.sha256(sidecar_bytes).hexdigest() != contract.get(
        "manifest_metadata_sha256"
    ):
        raise ValueError(
            "Manifest metadata checksum does not match evaluation contract"
        )
    sidecar = json.loads(sidecar_bytes)
    if not isinstance(sidecar, dict) or any(
        sidecar.get(key) != contract[key]
        for key in ("manifest_fingerprint", "split_fingerprint")
    ):
        raise ValueError("Manifest metadata disagrees with frozen dataset identity")
    output = resolved_root / evaluation.OUTPUT_RELATIVE
    if output.resolve() != output:
        raise ValueError("Final evaluation output path must not traverse symlinks")
    if output.exists() and not _allow_existing_outputs:
        raise FileExistsError(
            "Final evaluation already reserved; refusing repeated test access"
        )
    manifest_stat = manifest_path.stat()
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=resolved_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    report = {
        "status": "ready_for_authorization",
        "test_partition_opened": False,
        "membership_authentication": "after_explicit_open_before_any_prediction",
        "manifest_fingerprint": contract["manifest_fingerprint"],
        "split_fingerprint": contract["split_fingerprint"],
        "final_refit_plan": plan_record,
        "artifact_pairs": artifact_pairs,
        "config_sha256": actual_config_sha256,
        "refit_ledger_sha256": contract["refit_ledger_sha256"],
        "manifest_metadata_sha256": contract["manifest_metadata_sha256"],
        "contract_sha256": _sha256_file(contract_path),
        "source_code_fingerprint": _source_code_fingerprint(resolved_root),
        "git_commit": git_commit,
        "environment": build_environment_report(TRACKED_PACKAGES),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "protocol": evaluation.PROTOCOL,
        "manifest_file_stat": {
            "size": manifest_stat.st_size,
            "mtime_ns": manifest_stat.st_mtime_ns,
        },
        "output_directory": evaluation.OUTPUT_RELATIVE.as_posix(),
    }
    report["preflight_sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    return report


def _read_run_inputs(
    root: Path, config_path: Path, preflight: dict
) -> tuple[dict, dict]:
    resolved_config = config_path if config_path.is_absolute() else root / config_path
    config_bytes = resolved_config.read_bytes()
    contract_path = root / "reports/experiments/phase10_final_evaluation_contract.json"
    contract_bytes = contract_path.read_bytes()
    if (
        hashlib.sha256(config_bytes).hexdigest() != preflight["config_sha256"]
        or hashlib.sha256(contract_bytes).hexdigest() != preflight["contract_sha256"]
    ):
        raise ValueError("Evaluation inputs changed after preflight")
    return json.loads(config_bytes), json.loads(contract_bytes)


def run_final_evaluation(
    project_root: Path,
    config_path: Path,
    *,
    open_test: bool = False,
    preflight_sha256: str | None = None,
) -> dict:
    """Reserve one attempt before any manifest/label/image loading."""
    if open_test is not True or not preflight_sha256:
        raise PermissionError(
            "Explicit test-opening authorization and preflight checksum are required"
        )
    root = project_root.resolve()
    preflight = run_final_evaluation_preflight(root, config_path)
    if preflight_sha256 != preflight["preflight_sha256"]:
        raise ValueError("Authorized preflight checksum is stale or incorrect")
    config, contract = _read_run_inputs(root, config_path, preflight)
    output = root / evaluation.OUTPUT_RELATIVE
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()  # Atomic reservation: never reuse or remove this directory.
    evaluation.write_evidence(
        output / "started.json",
        {
            "status": "started",
            "pid": os.getpid(),
            "started_at_utc": datetime.now(UTC).isoformat(),
            "authorized_preflight": preflight,
        },
    )
    try:
        torch.set_num_threads(evaluation.PROTOCOL["torch_num_threads"])
        rows = evaluation.load_test_rows(root, config, contract)
        evaluation.write_evidence(
            output / "membership.json",
            {
                "test_ids_sha256": hashlib.sha256(
                    "\n".join(row["relative_path"] for row in rows).encode()
                ).hexdigest(),
                "rows": [
                    {
                        key: row[key]
                        for key in (
                            "relative_path",
                            "sha256",
                            "canonical_patient_id",
                            "leakage_group_id",
                            "label",
                        )
                    }
                    for row in rows
                ],
            },
        )
        models = {}
        for model_key in MODEL_ORDER:
            if (
                run_final_evaluation_preflight(
                    root, config_path, _allow_existing_outputs=True
                )
                != preflight
            ):
                raise ValueError(
                    "Evaluation identity changed during the authorized run"
                )
            report = evaluation.evaluate_model(root, rows, model_key, config, output)
            report["predictions_sha256"] = _sha256_file(
                output / f"{model_key}_predictions.jsonl"
            )
            paths = configured_artifact_paths(
                model_key, config, root, lifecycle_profile="final_refit_pending_test"
            )
            report["artifact_size_bytes"] = paths.artifact.stat().st_size
            report["native_score"] = config["models"][model_key]["score"]
            models[model_key] = report
        if (
            run_final_evaluation_preflight(
                root, config_path, _allow_existing_outputs=True
            )
            != preflight
        ):
            raise ValueError("Evaluation identity changed before evidence publication")
        summary = {
            "schema_version": 1,
            "status": "primary_complete_pending_replay",
            "scope": "heldout_test_once_no_reselection",
            "preflight": preflight,
            "membership_sha256": _sha256_file(output / "membership.json"),
            "models": models,
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "disclaimer": "Educational research only; not a diagnostic system. Scores are uncalibrated.",
        }
        evaluation.write_evidence(output / "summary.json", summary)
        evaluation.write_evidence(
            output / "summary_checksum.json",
            {"summary_sha256": _sha256_file(output / "summary.json")},
        )
        return summary
    except BaseException as error:
        evaluation.write_evidence(
            output / "failed.json",
            {
                "status": "failed_review_required_no_automatic_retry",
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


def verify_saved_predictions(project_root: Path, config_path: Path) -> dict:
    """One fixed replay; compare saved results without generating new metrics."""
    root = project_root.resolve()
    output = root / evaluation.OUTPUT_RELATIVE
    preflight = run_final_evaluation_preflight(
        root, config_path, _allow_existing_outputs=True
    )
    summary_path = output / "summary.json"
    checksum = json.loads(
        (output / "summary_checksum.json").read_text(encoding="utf-8")
    )
    if checksum.get("summary_sha256") != _sha256_file(summary_path):
        raise ValueError("Saved evaluation summary checksum mismatch")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["preflight"] != preflight:
        raise ValueError(
            "Replay source, environment or input identity differs from the original run"
        )
    started = json.loads((output / "started.json").read_text(encoding="utf-8"))
    if started["authorized_preflight"] != preflight:
        raise ValueError("Replay identity disagrees with authorized start record")
    if started["pid"] == os.getpid():
        raise ValueError("Saved predictions must be reloaded in a fresh process")
    if summary["membership_sha256"] != _sha256_file(output / "membership.json"):
        raise ValueError("Saved membership checksum mismatch")
    for model_key in MODEL_ORDER:
        if summary["models"][model_key]["predictions_sha256"] != _sha256_file(
            output / f"{model_key}_predictions.jsonl"
        ):
            raise ValueError("Saved predictions checksum mismatch")
    verification = output / "replay_verification"
    verification.mkdir()  # A second replay is never automatic.
    evaluation.write_evidence(
        verification / "started.json",
        {
            "pid": os.getpid(),
            "preflight_sha256": preflight["preflight_sha256"],
        },
    )
    config, contract = _read_run_inputs(root, config_path, preflight)
    torch.set_num_threads(evaluation.PROTOCOL["torch_num_threads"])
    rows = evaluation.load_test_rows(root, config, contract)
    membership = json.loads((output / "membership.json").read_text(encoding="utf-8"))
    if [row["relative_path"] for row in rows] != [
        row["relative_path"] for row in membership["rows"]
    ]:
        raise ValueError("Replay membership differs from saved primary evaluation")
    for model_key in MODEL_ORDER:
        model = evaluation.load_final_model(model_key, config, root)
        path = output / f"{model_key}_predictions.jsonl"
        with path.open(encoding="utf-8") as handle:
            saved = [json.loads(line) for line in handle]
        if len(saved) != len(rows):
            raise ValueError("Replay prediction count mismatch")
        for row, expected in zip(rows, saved, strict=True):
            actual = evaluation.prediction_record(root, row, model_key, model, config)
            for key in actual:
                if key == "elapsed_seconds":
                    continue
                if key == "model_score":
                    if (
                        abs(actual[key] - expected[key])
                        > evaluation.PROTOCOL["score_absolute_tolerance"]
                    ):
                        raise ValueError(f"Replay score mismatch for {model_key}")
                elif actual[key] != expected[key]:
                    raise ValueError(
                        f"Replay prediction mismatch for {model_key}: {key}"
                    )
    report = {
        "status": "verified",
        "model_count": len(MODEL_ORDER),
        "record_count_per_model": len(rows),
        "pid": os.getpid(),
        "preflight_sha256": preflight["preflight_sha256"],
        "score_absolute_tolerance": evaluation.PROTOCOL["score_absolute_tolerance"],
    }
    evaluation.write_evidence(verification / "verified.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preflight or explicitly open the one-time final evaluation"
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--open-test", action="store_true")
    actions.add_argument(
        "--verify-saved",
        action="store_true",
        help="Run once in a fresh process after primary evaluation; no new metrics or decisions",
    )
    parser.add_argument("--preflight-sha256")
    args = parser.parse_args()
    if args.open_test:
        result = run_final_evaluation(
            args.project_root,
            args.config,
            open_test=True,
            preflight_sha256=args.preflight_sha256,
        )
    elif args.verify_saved:
        result = verify_saved_predictions(args.project_root, args.config)
    else:
        if args.preflight_sha256:
            parser.error("--preflight-sha256 requires --open-test")
        result = run_final_evaluation_preflight(args.project_root, args.config)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
