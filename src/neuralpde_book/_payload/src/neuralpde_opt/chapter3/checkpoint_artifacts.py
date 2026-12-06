"""Validate committed epoch journals and recover their derived artifacts.

The journal is never rewritten here. Sealed runs are read-only: a damaged or
incoherent COMPLETE record fails instead of being silently repaired/resealed.
"""
from collections.abc import Mapping
import json
import math
from pathlib import Path

import torch


def same_values(left, right):
    """Compare checkpoint values without serialization or random-number draws."""
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.dtype == right.dtype and left.shape == right.shape
                and torch.equal(left.detach().cpu(), right.detach().cpu()))
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (isinstance(left, Mapping) and isinstance(right, Mapping)
                and left.keys() == right.keys()
                and all(same_values(left[key], right[key]) for key in left))
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (type(left) is type(right) and len(left) == len(right)
                and all(same_values(a, b) for a, b in zip(left, right)))
    return type(left) is type(right) and left == right


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _model(values, name, template=None):
    _require(isinstance(values, Mapping) and bool(values), 'Invalid ' + name)
    for value in values.values():
        _require(isinstance(value, torch.Tensor) and bool(value.numel())
                 and torch.isfinite(value).all().item(), 'Nonfinite or invalid ' + name)
    if template is not None:
        _require(values.keys() == template.keys(), name + ' tensor keys differ')
        _require(all(values[key].shape == template[key].shape and values[key].dtype == template[key].dtype
                     for key in values), name + ' tensor shape/dtype differs')


def validate_committed(state, identity, epochs, *, model_template=None, expected_steps=None):
    """Validate identity, full epoch history and earliest validation selection."""
    _require(isinstance(state, Mapping) and state.get('identity') == identity, 'Checkpoint identity changed')
    _require(type(epochs) is int and epochs > 0, 'Invalid configured epoch budget')
    epoch = state.get('epoch')
    _require(type(epoch) is int and 0 <= epoch <= epochs, 'Invalid committed epoch')
    history = state.get('history')
    _require(isinstance(history, list) and len(history) == epoch, 'Checkpoint history length differs from epoch')
    _require(all(isinstance(row, dict) and row.get('epoch') == index
                 and type(row.get('epoch')) is int for index, row in enumerate(history, 1)),
             'Checkpoint history is incomplete or out of order')
    for row in history:
        score = row.get('val_l2')
        _require(type(score) in (int, float) and math.isfinite(score) and score >= 0,
                 'Invalid validation score in checkpoint history')
        _require(all(not isinstance(value, float) or math.isfinite(value) for value in row.values()),
                 'Nonfinite checkpoint history value')
    for key in ('optimizer_steps', 'steps', 'sample_visits', 'visits', 'input_visits',
                'supervised_label_visits', 'physics_input_visits', 'operator_visits'):
        if key in state:
            _require(type(state[key]) is int and state[key] >= 0, 'Invalid checkpoint counter: ' + key)
            if epoch == 0:
                _require(state[key] == 0, 'Nonzero counter in epoch-zero checkpoint: ' + key)
    if expected_steps is not None:
        key = 'optimizer_steps' if 'optimizer_steps' in state else 'steps'
        _require(state.get(key) == expected_steps, 'Checkpoint optimizer-step budget differs')
    elapsed = state.get('elapsed_seconds')
    _require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0,
             'Invalid checkpoint elapsed time')
    _model(state.get('model'), 'committed model', model_template)
    if epoch == 0:
        _require(state.get('best_epoch') == 0 and state.get('best_model') is None
                 and state.get('best_score') == float('inf'), 'Invalid epoch-zero selection')
    else:
        selected = min(history, key=lambda row: row['val_l2'])
        _require(type(state.get('best_epoch')) is int and state['best_epoch'] == selected['epoch']
                 and state.get('best_score') == selected['val_l2'], 'Checkpoint best selection differs from history')
        _model(state.get('best_model'), 'selected model', state['model'])
        if state['best_epoch'] == epoch:
            _require(same_values(state['best_model'], state['model']), 'Latest selected weights differ from committed weights')


def best_payload(state):
    payload = dict(identity=state['identity'], model=state['best_model'],
                   best_epoch=state['best_epoch'], best_score=state['best_score'])
    if 'normalization' in state:
        payload['normalization'] = state['normalization']
    return payload


def validate_run_artifacts(path, expected_identity=None, epochs=None, *, state=None,
                           repair=False, save=None, dump=None, model_template=None,
                           expected_steps=None, state_fields=None, require_complete=False):
    """Read last.pt, validate it, and optionally repair unsealed best/history.

    Callers pass their exact current identity before any recovery writes. A
    supplied in-memory state must match the actual committed journal. On a
    valid run this function makes no writes and leaves all tensor/RNG states
    and serialized bytes unchanged. It returns the independently loaded state.
    """
    path = Path(path)
    try:
        artifact_identity = json.loads((path / 'identity.json').read_text())
    except (OSError, ValueError) as error:
        raise ValueError('Missing or invalid run identity') from error
    identity = artifact_identity if expected_identity is None else expected_identity
    _require(artifact_identity == identity, 'Run identity changed')
    if epochs is None:
        epochs = identity.get('config', {}).get('epochs')
    if not (path / 'last.pt').is_file():
        raise ValueError('No committed last.pt; use a new run directory for a deterministic restart, not exact resume')
    try:
        committed = torch.load(path / 'last.pt', map_location='cpu', weights_only=True)
    except Exception as error:
        raise ValueError('Unreadable committed last.pt') from error
    validate_committed(committed, identity, epochs, model_template=model_template, expected_steps=expected_steps)
    if state is not None:
        _require(same_values(state, committed), 'Supplied state differs from committed last.pt')
    for key, value in (state_fields or {}).items():
        _require(same_values(committed.get(key), value), 'Checkpoint field differs: ' + key)
    if require_complete:
        _require(committed['epoch'] == epochs, 'Cannot certify an unfinished epoch budget')
    expected = best_payload(committed) if committed['best_model'] is not None else None
    try:
        current_history = json.loads((path / 'history.json').read_text())
    except (OSError, ValueError):
        current_history = None
    try:
        current_best = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
    except Exception:
        current_best = None
    history_ok = same_values(current_history, committed['history'])
    best_ok = ((not (path / 'best.pt').exists()) if expected is None else same_values(current_best, expected))
    if not (history_ok and best_ok):
        _require(repair and not (path / 'COMPLETE').exists(), 'Derived best/history differs from committed checkpoint')
        _require(expected is not None or best_ok, 'Epoch-zero checkpoint has an unexpected selected model')
        _require(callable(save) and callable(dump), 'Recovery needs atomic artifact writers')
        if not best_ok:
            save(path / 'best.pt', expected)
        if not history_ok:
            dump(path / 'history.json', committed['history'])
    return committed
