"""Lifecycle must recompute scientific gates, never trust a completion label."""
import json
import subprocess
import sys

import pytest
import book_extensions as api


@pytest.mark.parametrize("identifier", ["gpinn","adaptive-sampling","strong-operator","temporal-fem-nn"])
def test_new_accuracy_branches_reject_missing_measurements_and_forged_success(identifier):
    row=next(row for row in api.inventory() if row["id"]==identifier)
    for report in ({},{"accuracy":{"passed":True}},
                   {"evaluation":{"accuracy":{"passed":True}},"verification":{"scientific_acceptance":"passed"}}):
        checks=api._science(row,report)
        assert checks and any(value is False for value in checks.values())
        assert not any(value is None for value in checks.values())


def test_all_new_gates_import_and_run_without_solver_imports():
    script="""
import json,sys,book_extensions as b
for r in b.inventory():
    if r['id'] in {'gpinn','adaptive-sampling','strong-operator','temporal-fem-nn'}:
        b._science(r,{})
print(json.dumps(sorted(set(sys.modules)&{'torch','numpy','scipy'})))
"""
    result=subprocess.run([sys.executable,"-B","-c",script],cwd=api.ROOT,capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)==[]


def test_verify_cli_returns_nonzero_for_verified_but_inaccurate_model(monkeypatch):
    monkeypatch.setattr(api,"verify_case",lambda *args:{"verified":True,"accuracy_targets_met":False})
    assert api.main(["verify","--id","gpinn","--seed","0"])==2


@pytest.mark.parametrize("verified,accuracy,exit_code", [
    (True, False, 2), (False, None, 1), (True, True, 0),
])
def test_package_driver_preserves_scientific_exit_status(monkeypatch, verified, accuracy, exit_code):
    import book_driver
    monkeypatch.setattr(api, "verify_case", lambda *args: {
        "verified": verified, "accuracy_targets_met": accuracy,
    })
    monkeypatch.setattr(sys, "argv", ["book_driver.py", "extension-verify",
                                    "--extension-id", "gpinn", "--seed", "0"])
    with pytest.raises(SystemExit) as result:
        book_driver.main()
    assert result.value.code == exit_code
