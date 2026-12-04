import json
import sys
from pathlib import Path

import pytest

from malaria_detection.reporting import environment_report as env_rep


def test_build_environment_report_uses_installed_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_version(package_name: str) -> str:
        assert package_name == "numpy"
        return "2.4.5"

    monkeypatch.setattr(
        env_rep.metadata,
        "version",
        fake_version,
    )

    report = env_rep.build_environment_report(("numpy",))

    assert report["packages"] == {"numpy": "2.4.5"}


def test_build_environment_report_includes_python_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        env_rep.platform,
        "python_version",
        lambda: "3.11.9",
    )
    monkeypatch.setattr(
        env_rep.platform,
        "python_implementation",
        lambda: "CPython",
    )

    report = env_rep.build_environment_report(())

    assert report["python"] == {
        "version": "3.11.9",
        "implementation": "CPython",
    }


def test_write_environment_report_writes_json(tmp_path) -> None:
    output_path = tmp_path / "environment.json"
    report = {
        "numpy": "2.4.6",
        "pandas": "3.0.5",
    }

    env_rep.write_environment_report(report, output_path)

    with output_path.open("r", encoding="utf-8") as env_report_file:
        assert env_report_file.read() == json.dumps(report, indent=2) + "\n"


def test_generate_environment_report_reports_tracked_packages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    def fake_version(package_name: str) -> str:
        return f"{package_name}-fake-version"

    monkeypatch.setattr(
        env_rep.metadata,
        "version",
        fake_version,
    )

    output_path = tmp_path / "report.json"
    env_rep.generate_environment_report(output_path)

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    expected_packages = {
        package_name: f"{package_name}-fake-version"
        for package_name in env_rep.TRACKED_PACKAGES
    }

    assert saved_report["packages"] == expected_packages


def test_main_uses_output_argument(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    output_path = tmp_path / "report.json"
    received_output_paths: list[Path] = []
    
    def fake_generate_environment_report(received_output_path: Path) -> None:
        received_output_paths.append(received_output_path)

    monkeypatch.setattr(
        env_rep,
        "generate_environment_report",
        fake_generate_environment_report,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "environment_report",
            "--output",
            str(output_path),
        ],
    )

    env_rep.main()
    assert received_output_paths == [output_path]
