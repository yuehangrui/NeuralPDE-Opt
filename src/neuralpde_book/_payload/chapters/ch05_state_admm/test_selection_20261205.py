"""Coordinator regression: the first actually converged iterate must be returned."""
from unittest.mock import patch

import numpy as np

from chapters.ch05_state_admm.algorithm import solve
from chapters.ch05_state_admm.problem import Config


def test_a_converged_inner_backend_outcome_is_not_discarded_by_raw_score():
    # These are deliberately different outer/inner scales. The earlier result
    # has the smaller raw norm (2e-7), but fails the 1e-7 inner criterion.
    # The later result passes both 1e-6 outer criteria and the inner criterion.
    # Replacing <= on any one residual or selecting raw score alone breaks it.
    settings = Config(inner='exact', grid=4, outer_steps=2,
                      tolerance=1e-6, inner_tolerance=1e-7)
    fields = {key: np.zeros((3, 3)) for key in (
        'y', 'u', 'z', 'multiplier', 'previous_y', 'previous_multiplier')}
    first = dict(fields, primal_l2=0., dual_l2=0.,
                 inner_control_residual_l2=2e-7, inner_gradient_l2=2e-7,
                 solver_kind='classical_exact', inner_converged=False)
    second = dict(fields, primal_l2=5e-7, dual_l2=5e-7,
                  inner_control_residual_l2=0., inner_gradient_l2=0.,
                  solver_kind='classical_exact', inner_converged=True)
    # The expensive numerical backend is not under test here; the real outer
    # coordinator consumes its finite diagnostics and decides when to stop.
    with patch('chapters.ch05_state_admm.algorithm.outer_step',
               side_effect=[first, second]):
        outcome = solve(settings)
    assert outcome['final_iterate_converged'] is True
    assert outcome['selected_outer_step'] == 2
    assert outcome['converged'] is True
