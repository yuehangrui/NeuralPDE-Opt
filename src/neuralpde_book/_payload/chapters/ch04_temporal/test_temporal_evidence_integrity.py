"""Shape and directional-derivative contracts must not pass by broadcasting."""
from dataclasses import replace

import pytest
import torch

from chapters.ch04_temporal.temporal import TemporalConfig, TemporalHybrid


def _model():
    model = TemporalHybrid(TemporalConfig(n_elements=3, time_steps=1,
                                        hidden_width=1, hidden_depth=1,
                                        quadrature_order=3))
    model._set_parameters(torch.zeros_like(model.net.pack()))
    return model


@pytest.mark.parametrize('field', ['expected_gradient', 'expected_trajectory'])
def test_checkpoint_evidence_rejects_broadcastable_incomplete_shape(tmp_path, field):
    model = _model()
    observations = model.forward()
    checkpoint = tmp_path / 'shape.pt'
    model.save_checkpoint(checkpoint, observations)
    restored = TemporalHybrid.load_checkpoint(checkpoint)
    if field == 'expected_gradient':
        restored._checkpoint_record[field] = torch.zeros(1, dtype=model.dtype)
    else:
        # Both spatial nodes are symmetric: a one-column trajectory would
        # numerically broadcast to the correct full shape in torch.allclose.
        restored._checkpoint_record[field] = observations[:, :1]
    with pytest.raises(ValueError, match='shape'):
        restored.verify_checkpoint()


@pytest.mark.parametrize('indices', [(), (True,), (0.0,), (0, 0), (-1,), (999,)])
def test_gradient_check_rejects_empty_noninteger_duplicate_or_out_of_range_indices(indices):
    with pytest.raises((ValueError, IndexError), match='indices|index'):
        _model().gradient_check(indices=indices)


def test_gradient_check_validates_selection_before_forward(monkeypatch):
    model = _model()
    def unexpected_solve(*args, **kwargs):
        pytest.fail('invalid derivative selection must fail before a PDE solve')
    monkeypatch.setattr(model, 'discrete_adjoint', unexpected_solve)
    with pytest.raises(ValueError, match='indices|index'):
        model.gradient_check(indices=())


def test_newton_budget_must_meet_requested_tolerance_not_one_hundred_times_it(monkeypatch):
    model = _model()
    model.config = replace(model.config, newton_iterations=1, newton_tolerance=1e-8)
    # After the only Newton correction the residual is still 10*tolerance.
    # It must not be silently reported as a converged forward step.
    def residual(y, *args, **kwargs):
        return y + 1e-7
    monkeypatch.setattr(model, 'residual', residual)
    monkeypatch.setattr(torch.autograd.functional, 'jacobian',
                        lambda *args, **kwargs: torch.eye(2, dtype=model.dtype))
    # Start at zero: choose a stalled correction through a zero solve result.
    monkeypatch.setattr(torch.linalg, 'solve', lambda a, r: torch.zeros_like(r))
    with pytest.raises(RuntimeError, match='converge'):
        model._step(torch.zeros(2, dtype=model.dtype), model.times[0], model.times[1],
                    model.net.pack().detach())
