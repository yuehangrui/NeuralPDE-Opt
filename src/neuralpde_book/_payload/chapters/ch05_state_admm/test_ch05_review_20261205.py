"""Independent Chapter 5 mathematical/semantic replay regressions (CPU, tiny budgets)."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pytest
import torch

from chapters.ch05_state_admm import training as state_training
from chapters.ch05_state_admm.problem import Config as StateConfig
from chapters.ch05_state_admm.algorithm import _converged
from chapters.ch05_interface import training as interface_training
from chapters.ch05_interface.problem import InterfaceProblem
from chapters.ch05_interface_control import training as control_training
from chapters.ch05_interface_control.model import InterfaceControlNet, kkt_residuals
from chapters.ch05_interface_control.problem import InterfaceControlProblem
from chapters.ch05_obstacle import training as obstacle_training
from chapters.ch05_sparse import workflow as sparse_workflow


def _rewrite_member(folder, name, value, *, nested=False):
    """Rehash changed evidence, so semantic replay rather than SHA catches it."""
    member = folder / name
    if name.endswith('.pt'):
        torch.save(value, member)
    else:
        member.write_text(json.dumps(value), encoding='utf-8')
    manifest_path = folder / ('run_manifest.json' if (folder / 'run_manifest.json').exists() else 'manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    members = manifest['artifacts'] if nested or 'artifacts' in manifest else manifest
    members[name] = hashlib.sha256(member.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')


def test_state_verify_recomputes_rehashed_raw_metric_and_selected_residual():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / 'state'
        state_training.run(StateConfig(inner='exact', grid=8, outer_steps=3), folder)
        assert state_training.verify(folder)['verified']
        report = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        original = copy.deepcopy(report)
        report['evaluation']['raw_state_violation'] = 999.0
        _rewrite_member(folder, 'metrics.json', report)
        with pytest.raises(ValueError, match='fresh evaluation differs'):
            state_training.verify(folder)
        _rewrite_member(folder, 'metrics.json', original)
        history = json.loads((folder/'history.json').read_text(encoding='utf-8'))
        history[-1]['dual_l2'] *= 2
        history[-1]['selection_score'] = sum(history[-1][key]**2 for key in (
            'primal_l2', 'dual_l2', 'inner_control_residual_l2'))**.5
        _rewrite_member(folder, 'history.json', history)
        with pytest.raises(ValueError, match='fresh evaluation differs|selection'):
            state_training.verify(folder)


def test_state_replay_rejects_rehashed_previous_iterate_and_fd_control():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / 'state'
        state_training.run(StateConfig(inner='exact', grid=8, outer_steps=2), folder)
        checkpoint = torch.load(folder/'best.pt', weights_only=True)
        original = copy.deepcopy(checkpoint)
        checkpoint['outer_input']['multiplier'][0, 0] += .1
        _rewrite_member(folder, 'best.pt', checkpoint)
        with pytest.raises(ValueError, match='projection|multiplier'):
            state_training.verify(folder)
        _rewrite_member(folder, 'best.pt', original)
        checkpoint = copy.deepcopy(original)
        checkpoint['outer_input'].pop('y')
        _rewrite_member(folder, 'best.pt', checkpoint)
        with pytest.raises(ValueError, match='outer input'):
            state_training.verify(folder)


def test_interface_load_fails_closed_on_missing_source_key_and_rehashed_metric():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / 'interface'
        interface_training.train_interface(InterfaceProblem(), folder, formulation='soft', steps=2, width=6)
        assert interface_training.verify(folder)['verified']
        checkpoint = torch.load(folder/'checkpoint.pt', weights_only=True)
        original = copy.deepcopy(checkpoint)
        for replacement in ({}, {key: val for key, val in original['sources'].items() if key != 'model.py'}):
            changed = copy.deepcopy(original)
            changed['sources'] = replacement
            _rewrite_member(folder, 'checkpoint.pt', changed)
            with pytest.raises(ValueError, match='source identity'):
                interface_training.load_model(folder)
        _rewrite_member(folder, 'checkpoint.pt', original)
        report = json.loads((folder/'report.json').read_text(encoding='utf-8'))
        report['evaluation']['control_l2_error'] = 0.0
        _rewrite_member(folder, 'report.json', report)
        with pytest.raises(ValueError, match='fresh evaluation differs'):
            interface_training.load_model(folder)


def test_interface_control_residuals_and_prescribed_data_do_not_access_reference():
    problem = InterfaceControlProblem()
    model = InterfaceControlNet(problem, width=6)
    xm = torch.tensor([[.12], [.34]], dtype=torch.float64)
    xp = torch.tensor([[.63], [.89]], dtype=torch.float64)
    with patch('chapters.ch05_interface_control.reference.exact_reference', side_effect=AssertionError('oracle in loss')):
        yd_m = control_training._desired(problem, xm, 'minus')
        yd_p = control_training._desired(problem, xp, 'plus')
        for targets in ((None, None), (yd_m, yd_p)):
            residuals = kkt_residuals(model, problem, xm, xp, *targets)
            loss = sum(value.square().mean() for value in residuals.values())
            assert torch.isfinite(loss)
            loss.backward()
            model.zero_grad(set_to_none=True)
    torch.testing.assert_close(yd_m, .991*xm-xm*xm-.02)
    z = xp-.5
    torch.testing.assert_close(yd_p, .5455+.309*z-2.8*z*z-.16)


def test_interface_control_green_identity_has_positive_trace_projection_sign():
    """Independent state recovery/quadrature, not either implementation oracle."""
    problem = InterfaceControlProblem(interface=.37, beta_minus=2., beta_plus=5.,
                                      boundary_left=.2, boundary_right=-.1)
    xi, bm, bp, alpha = problem.interface, problem.beta_minus, problem.beta_plus, problem.alpha
    dm, dp = -problem.forcing('minus')/bm, -problem.forcing('plus')/bp
    matrix = np.array([[0., 1., 0., 0.], [0., 0., 1., 1.],
                       [-xi, -1., xi, 1.], [-bm, 0., bp, 0.]])
    nodes, weights = np.polynomial.legendre.leggauss(80)
    xm, wm = .5*xi*(nodes+1), .5*xi*weights
    xp, wp = xi+.5*(1-xi)*(nodes+1), .5*(1-xi)*weights
    yd_m, yd_p = problem.desired_state(xm, 'minus'), problem.desired_state(xp, 'plus')

    def recover(u):
        rhs = [problem.boundary_left, problem.boundary_right-.5*dp,
               problem.value_jump-.5*(dp-dm)*xi*xi,
               problem.flux_jump+u-(bp*dp-bm*dm)*xi]
        am, cm, ap, cp = np.linalg.solve(matrix, rhs)
        return .5*dm*xm*xm+am*xm+cm, .5*dp*xp*xp+ap*xp+cp

    def objective(u):
        ym, yp = recover(u)
        return .5*np.dot(wm, (ym-yd_m)**2)+.5*np.dot(wp, (yp-yd_p)**2)+.5*alpha*u*u

    u, eps = .083, 1e-5
    ym, yp = recover(u)
    rm, rp = xi/bm, (1-xi)/bp
    p_trace = (rp*np.dot(wm, xm/bm*(ym-yd_m))
               + rm*np.dot(wp, (1-xp)/bp*(yp-yd_p)))/(rm+rp)
    slope = (objective(u+eps)-objective(u-eps))/(2*eps)
    assert abs(p_trace) > 1e-5
    assert slope == pytest.approx(alpha*u-p_trace, abs=2e-10)
    assert abs(slope-(alpha*u+p_trace)) > 1e-5


def test_interface_control_verify_recomputes_accuracy_flag():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / 'control'
        report = control_training.train_interface_control(InterfaceControlProblem(), folder,
                                                          steps=2, width=6, points_per_side=8)
        assert control_training.verify(folder)['verified']
        report['accuracy_targets_met'] = not report['accuracy_targets_met']
        _rewrite_member(folder, 'report.json', report)
        with pytest.raises(ValueError, match='accuracy flag'):
            control_training.verify(folder)


def test_obstacle_verify_recomputes_all_metrics_and_stage2_control():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / 'obstacle'
        settings = obstacle_training.Config(width=3, steps=2, batch=12, refine_steps=3, evaluation_n=8)
        obstacle_training.train(folder, settings)
        assert obstacle_training.verify(folder)['verified']
        metrics = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        original = copy.deepcopy(metrics)
        metrics['stage2']['8']['lower_energy_gap_fd'] = -123.0
        _rewrite_member(folder, 'metrics.json', metrics)
        with pytest.raises(ValueError, match='fresh evaluation differs'):
            obstacle_training.verify(folder)
        _rewrite_member(folder, 'metrics.json', original)
        checkpoint = torch.load(folder/'stage2.pt', weights_only=True)
        checkpoint['control'][0] += .1
        _rewrite_member(folder, 'stage2.pt', checkpoint)
        with pytest.raises(ValueError, match='changed the learned control'):
            obstacle_training.verify(folder)


@pytest.mark.parametrize(("key", "value"), [
    ("optimizer_iterations", -1), ("optimizer_iterations", True),
    ("optimizer_iterations", 1.0), ("optimizer_iterations", 4),
    ("function_evaluations", -1), ("function_evaluations", False),
    ("function_evaluations", 0), ("function_evaluations", 1.0),
    ("parameter_movement_l2", -1.0), ("parameter_movement_l2", True),
    ("parameter_movement_l2", float("nan")), ("parameter_movement_l2", float("inf")),
    ("inner_gradient_l2", -1.0), ("solver_kind", "classical_exact"),
    ("inner_converged", True), ("inner_converged", 0),
])
def test_state_history_rejects_impossible_optimizer_work(key, value):
    settings = StateConfig(inner="neural", inner_steps=3)
    row = dict(solver_kind="neural_coordinate_fd", optimizer_iterations=2,
               function_evaluations=3, parameter_movement_l2=.01,
               primal_l2=.01, dual_l2=.02, inner_gradient_l2=.03,
               inner_control_residual_l2=.001, selection_score=.023,
               inner_converged=False)
    state_training._validate_history_row(settings, row)
    with pytest.raises(ValueError, match="history"):
        state_training._validate_history_row(settings, row | {key: value})


def test_state_exact_history_keeps_classical_and_neural_work_distinct():
    settings = StateConfig(inner="exact", inner_tolerance=1e-12)
    row = dict(solver_kind="classical_exact", optimizer_iterations=0,
               function_evaluations=0, parameter_movement_l2=0.,
               primal_l2=.01, dual_l2=.02, inner_gradient_l2=1e-9,
               inner_control_residual_l2=7e-10, selection_score=.023,
               inner_converged=True)
    # Preserve exact_inner's existing 1e-9 diagnostic, not a new convergence rule.
    state_training._validate_history_row(settings, row)
    for key, value in (("optimizer_iterations", 1), ("function_evaluations", 1),
                       ("parameter_movement_l2", .1)):
        with pytest.raises(ValueError, match="history"):
            state_training._validate_history_row(settings, row | {key: value})


def test_state_verify_rejects_rehashed_work_history():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / "state-work"
        settings = StateConfig(inner="neural", grid=4, width=4, depth=1,
                               outer_steps=1, inner_steps=1)
        state_training.run(settings, folder)
        assert state_training.verify(folder)["verified"]
        original = json.loads((folder / "history.json").read_text(encoding="utf-8"))
        for key, value in (("optimizer_iterations", -1), ("optimizer_iterations", 2),
                           ("function_evaluations", 0), ("parameter_movement_l2", -1.),
                           ("solver_kind", "classical_exact"), ("outer_step", True),
                           ("inner_converged", not original[0]["inner_converged"])):
            changed = copy.deepcopy(original)
            changed[0][key] = value
            _rewrite_member(folder, "history.json", changed)
            with pytest.raises(ValueError, match="history"):
                state_training.verify(folder)


def test_obstacle_refinement_records_native_early_return_without_inventing_steps():
    from chapters.ch05_obstacle import core
    problem = core.ObstacleProblem()
    state, control = core.initial_parameters(width=3, seed=0)
    points = (torch.arange(12, dtype=torch.float64)[:, None] + .5) / 12

    def early_return(optimizer, closure):
        value = closure()
        closure()
        parameter = optimizer.param_groups[0]["params"][0]
        optimizer.state[parameter]["n_iter"] = 1
        optimizer.state[parameter]["func_evals"] = 2
        return value

    with patch.object(torch.optim.LBFGS, "step", early_return):
        result = core.refine_fixed_control(state, control, points, problem, steps=7)
    progress = result["optimizer_progress"]
    assert progress["requested_iteration_cap"] == 7
    assert progress["actual_iterations"] == 1
    assert progress["closure_evaluations"] == progress["native_function_evaluations"] == 2
    torch.testing.assert_close(result["control"], control, rtol=0, atol=0)
    obstacle_training._validate_refinement_progress(progress, obstacle_training.Config(refine_steps=7))


def test_obstacle_verify_binds_stage2_work_ledger_without_retraining():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / "obstacle-work"
        settings = obstacle_training.Config(width=3, steps=2, batch=12,
                                             refine_steps=3, evaluation_n=8)
        obstacle_training.train(folder, settings)
        verified = obstacle_training.verify(folder)
        assert verified["verified"]
        checkpoint = torch.load(folder / "stage2.pt", weights_only=True)
        progress = checkpoint["optimizer_progress"]
        assert 0 <= progress["actual_iterations"] <= settings.refine_steps
        assert progress["closure_evaluations"] == progress["native_function_evaluations"]
        assert "requested iteration cap" in verified["budget_completion_semantics"]
        for key, value in (("actual_iterations", -1), ("actual_iterations", 4),
                           ("actual_iterations", True), ("closure_evaluations", -1),
                           ("native_function_evaluations", -1), ("requested_iteration_cap", 4)):
            changed = copy.deepcopy(checkpoint)
            changed["optimizer_progress"][key] = value
            _rewrite_member(folder, "stage2.pt", changed)
            with pytest.raises(ValueError, match="stage-2"):
                obstacle_training.verify(folder)


def test_sparse_green_matrix_and_neural_loss_use_no_reference_labels():
    settings = sparse_workflow.Config(train_n=16, eval_n=(24, 32), width=8, iterations=2)
    model = sparse_workflow.build_model(settings)
    x, green, source, target = sparse_workflow._training_objects(settings)
    dense = 16**2*(2*np.eye(15)-np.eye(15, k=1)-np.eye(15, k=-1))
    np.testing.assert_allclose(dense @ green.numpy(), np.eye(15), atol=2e-14)
    with patch('chapters.ch05_sparse.reference.Grid.reference', side_effect=AssertionError('oracle in loss')):
        loss = sparse_workflow._loss(model, settings, (x, green, source, target))
        loss.backward()
    assert model.hidden.weight.grad is not None
    assert float(model.hidden.weight.grad.abs().sum()) > 0

def test_obstacle_verify_rejects_broadcastable_rehashed_field_shape():
    """A leading singleton dimension preserves np.allclose but not the schema."""
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)/"obstacle-shape"
        settings = obstacle_training.Config(width=3, steps=1, batch=12,
                                             refine_steps=2, evaluation_n=8)
        obstacle_training.train(folder, settings)
        assert obstacle_training.verify(folder)["verified"]
        member = folder/"stage1-grid8.npz"
        with np.load(member, allow_pickle=False) as archive:
            fields = {key: np.array(archive[key], copy=True) for key in archive.files}
        name = next(key for key, value in fields.items() if value.ndim == 1 and value.size > 1)
        fields[name] = fields[name][None, :]
        np.savez_compressed(member, **fields)
        manifest_path = folder/"manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["artifacts"][member.name] = hashlib.sha256(member.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="field mismatch"):
            obstacle_training.verify(folder)


def test_interface_control_verify_rejects_bool_disguised_as_zero_metric():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)/"control-bool"
        report = control_training.train_interface_control(InterfaceControlProblem(), folder,
                                                          steps=1, width=6, points_per_side=8)
        assert control_training.verify(folder)["verified"]
        row = report["evaluations"][0]
        zero_key = next(key for key, value in row.items()
                        if isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0.)
        row[zero_key] = False
        _rewrite_member(folder, "report.json", report)
        with pytest.raises(ValueError, match="fresh evaluation differs"):
            control_training.verify(folder)
