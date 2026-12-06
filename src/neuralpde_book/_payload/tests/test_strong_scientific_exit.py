"""A native numerical failure must reach the shell and remain readable evidence."""
import json

import pytest

import book_extensions as lifecycle
from experiments.ch03_strong_operator import cli


@pytest.mark.parametrize("command,report", [
    ("evaluate", {"accuracy": {"passed": False}}),
    ("verify", {"status": "identity_verified", "scientific_acceptance": "failed"}),
])
def test_native_scientific_failure_returns_nonzero_with_report(monkeypatch, capsys, command, report):
    monkeypatch.setattr(cli, command + "_run", lambda *args, **kwargs: report)
    assert cli.main([command, "--run", "unused"]) == 2
    assert json.loads(capsys.readouterr().out) == report


@pytest.mark.parametrize("command,report", [
    ("evaluate", {"accuracy": {"passed": True}}),
    ("verify", {"status": "identity_verified", "scientific_acceptance": "passed"}),
])
def test_native_scientific_success_returns_zero(monkeypatch, command, report):
    monkeypatch.setattr(cli, command + "_run", lambda *args, **kwargs: report)
    assert cli.main([command, "--run", "unused"]) == 0


def test_lifecycle_keeps_native_accuracy_failure_as_measured_failure(monkeypatch, tmp_path):
    report = {"status": "identity_verified", "scientific_acceptance": "failed"}
    monkeypatch.setattr(lifecycle, "_run", lambda *args, **kwargs: (2, json.dumps(report), "audit.log"))
    monkeypatch.setattr(lifecycle, "_metrics", lambda *args: {"accuracy": {"passed": False}})
    monkeypatch.setattr(lifecycle, "_write", lambda *args: None)
    row = next(row for row in lifecycle.inventory() if row["id"] == "strong-operator")
    evidence, invalid = lifecycle._continuation_diagnostics(row, 0, tmp_path)
    assert invalid is None
    assert evidence["verification"] == report
