"""Report entry points find the checkout independently of module nesting."""

import sys

import malaria_detection
from malaria_detection.reporting import comparison_figures, patient_bootstrap


def test_figures_find_project_from_package_anchor(tmp_path, monkeypatch):
    package = tmp_path / "src/malaria_detection"
    monkeypatch.setattr(malaria_detection, "__file__", str(package / "__init__.py"))
    monkeypatch.setattr(comparison_figures, "__file__", str(package / "reporting/comparison_figures.py"))
    roots = []
    monkeypatch.setattr(comparison_figures, "generate_comparison_figures", roots.append)
    comparison_figures.main()
    assert roots == [tmp_path]


def test_bootstrap_finds_project_from_package_anchor(tmp_path, monkeypatch):
    package = tmp_path / "src/malaria_detection"
    monkeypatch.setattr(malaria_detection, "__file__", str(package / "__init__.py"))
    monkeypatch.setattr(patient_bootstrap, "__file__", str(package / "reporting/patient_bootstrap.py"))
    monkeypatch.setattr(sys, "argv", ["patient_bootstrap", "--evidence-root", str(tmp_path / "evidence")])
    calls = []
    monkeypatch.setattr(patient_bootstrap, "run_bootstrap", lambda *args: calls.append(args))
    patient_bootstrap.main()
    assert calls == [(tmp_path, tmp_path / "evidence")]
