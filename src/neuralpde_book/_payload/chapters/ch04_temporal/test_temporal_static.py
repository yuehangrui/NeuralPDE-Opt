"""Static contract checks for the temporal FEM--NN representative.

These checks intentionally inspect source/configuration only.  They do not import
the numerical implementation or run a solver; server-side numerical gates are
required before this branch can be called scientifically verified.
"""

from pathlib import Path
import ast
import json


ROOT = Path(__file__).parent


def _tree(name):
    return ast.parse((ROOT / name).read_text(encoding="utf-8"))


def _functions(tree):
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def test_temporal_public_hooks_are_present_without_importing_solver():
    names = _functions(_tree("temporal.py"))
    required = {
        "forward",
        "residual",
        "discrete_adjoint",
        "finite_difference_gradient",
        "gradient_check",
        "train",
        "save_checkpoint",
        "load_checkpoint",
        "verify_checkpoint",
    }
    assert required <= names


def test_theta_scheme_and_state_dependent_closure_are_explicit_in_source():
    source = (ROOT / "temporal.py").read_text(encoding="utf-8")
    assert "theta" in source
    assert "y_new" in source and "y_old" in source
    assert "closure" in source
    assert "autograd.functional.jacobian" in source


def test_config_contains_frozen_time_and_mesh_protocol():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    assert 0.0 <= config["theta"] <= 1.0
    assert config["n_elements"] >= 2
    assert config["time_steps"] >= 1
    assert config["t_final"] > 0.0
    assert config["dt"] == config["t_final"] / config["time_steps"]
    assert config["quadrature_order"] >= 1


def test_readme_marks_scientific_acceptance_pending():
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").lower().split())
    assert "pending" in text
    assert "finite-difference" in text or "finite difference" in text
    assert "discrete adjoint" in text
