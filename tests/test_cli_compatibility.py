"""Preserved command names forward arguments without executing real workflows."""

import importlib
import runpy
import sys

import pytest

COMMANDS = {
    "malaria_detection.manifest": "malaria_detection.dataset.manifest",
    "malaria_detection.feature_extraction": "malaria_detection.classical.feature_extraction",
    "malaria_detection.classical_validation": "malaria_detection.classical.classical_validation",
    "malaria_detection.cnn_stability_runner": "malaria_detection.cnn.cnn_stability_runner",
    "malaria_detection.environment_report": "malaria_detection.reporting.environment_report",
    "malaria_detection.cnn_geometry_audit": "malaria_detection.reporting.cnn_geometry_audit",
    "malaria_detection.comparison_figures": "malaria_detection.reporting.comparison_figures",
    "malaria_detection.patient_bootstrap": "malaria_detection.reporting.patient_bootstrap",
    "malaria_detection.final_refit_runner": "malaria_detection.finalization.final_refit_runner",
    "malaria_detection.final_evaluation_runner": "malaria_detection.finalization.final_evaluation_runner"
}


@pytest.mark.parametrize("old,new", COMMANDS.items())
def test_old_command_delegates_to_implementation(old, new, monkeypatch):
    implementation = importlib.import_module(new)
    argv = [old, "--maintenance-dispatch-check"]
    monkeypatch.setattr(sys, "argv", argv)
    calls = []

    def fake_main():
        calls.append(list(sys.argv))

    monkeypatch.setattr(implementation, "main", fake_main)
    namespace = runpy.run_module(old, run_name="__main__")
    assert namespace["main"] is fake_main
    assert calls == [argv]
