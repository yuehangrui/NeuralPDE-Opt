"""Accuracy is separate from a successful artifact or optimizer ledger check."""
import pytest

from chapters.ch02_adaptive import cli


@pytest.mark.parametrize("action", ["evaluate", "verify", "study-verify"])
def test_failed_accuracy_has_nonzero_native_cli_exit(action, monkeypatch, capsys):
    arm = {"traceability_passed": True, "accuracy": {"passed": False}}
    report = ({"traceability_passed": True, "fixed": arm, "rar": arm}
              if action == "study-verify" else arm)
    function = {"evaluate": "evaluate_run", "verify": "verify", "study-verify": "verify_study"}[action]
    monkeypatch.setattr(cli, function, lambda *a, **k: report)
    assert cli.main([action, "--output", "unused"]) != 0
    assert '"passed": false' in capsys.readouterr().out
