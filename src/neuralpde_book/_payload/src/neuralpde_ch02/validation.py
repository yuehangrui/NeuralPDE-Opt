"""Read-only configuration guards shared by training and experiment entry points.

This module deliberately has no NumPy, SciPy or Torch dependency. A successful
validation returns None and does not normalize or mutate the supplied protocol.
"""
from collections.abc import Mapping
import math
from numbers import Integral, Real


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def validate_training(config, dim):
    """Validate one dimension before creating outputs or optimizer state.

    Seeds, methods and tau inventories belong to their entry points. The dtype
    key is optional for the obstacle trainer; a supplied dtype must be float32
    or float64. Hidden-layer depth is nonnegative (zero gives a linear net).
    Mesh values count intervals per coordinate, not samples.
    """
    if not isinstance(config, Mapping):
        raise ValueError('Training configuration must be a mapping')
    if isinstance(dim, bool) or not isinstance(dim, Integral) or dim not in (1, 2):
        raise ValueError('Training dimension must be 1 or 2')
    for name in ('log_every', 'lbfgs_block', 'quadrature_order', 'validation_order'):
        _integer(config.get(name), name, 1)
    for name in ('adam_steps', 'lbfgs_steps'):
        _integer(config.get(name), name, 0)
    rate = config.get('learning_rate')
    try:
        valid_rate = (not isinstance(rate, bool) and isinstance(rate, Real)
                      and math.isfinite(rate) and rate > 0)
    except (TypeError, ValueError, OverflowError):
        valid_rate = False
    if not valid_rate:
        raise ValueError('learning_rate must be a finite positive number')
    if config.get('dtype', 'float64') not in ('float32', 'float64'):
        raise ValueError('dtype must be float32 or float64')
    problems = config.get('problems')
    if not isinstance(problems, Mapping) or not isinstance(problems.get(str(dim)), Mapping):
        raise ValueError(f'problems must contain the configuration for dimension {dim}')
    problem = problems[str(dim)]
    _integer(problem.get('width'), f'problems[{dim}].width', 1)
    _integer(problem.get('depth'), f'problems[{dim}].depth', 0)
    for name in ('train_n', 'validation_n'):
        _integer(problem.get(name), f'problems[{dim}].{name}', 2)
    if problem.get('weak_validation_n') is not None:
        _integer(problem['weak_validation_n'], f'problems[{dim}].weak_validation_n', 2)


def validate_reference_levels(levels):
    """Require three increasing uniform grids resolved by the finest grid."""
    if not isinstance(levels, (list, tuple)) or len(levels) < 3:
        raise ValueError('Reference levels need at least three distinct increasing grids')
    for level in levels:
        _integer(level, 'Reference level', 2)
    if any(left >= right for left, right in zip(levels, levels[1:])):
        raise ValueError('Reference levels must be distinct and strictly increasing')
    if any(levels[-1] % level for level in levels[:-1]):
        raise ValueError('Each coarse reference grid must divide the finest grid')
