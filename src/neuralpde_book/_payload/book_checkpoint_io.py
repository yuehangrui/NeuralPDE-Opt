"""Restricted checkpoint loading for model, optimizer and numeric metadata.

This module never retries with unrestricted pickle loading. Historical NumPy
metadata is supported only when explicitly requested and only within one
scoped, fixed allowlist. Checkpoint identity and numerical validity remain the
responsibility of the calling experiment's existing audit.
"""

from collections import OrderedDict
import importlib
import pickle
import re
import sys
from threading import RLock

import numpy as np
import torch


_LOAD_LOCK = RLock()
_NUMERIC_DTYPES = (
    np.bool_, np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.uint16, np.uint32, np.uint64,
    np.float16, np.float32, np.float64, np.complex64, np.complex128,
)
_STOCK_TORCH_GLOBAL_NAMES = (
    ("torch._dynamo.decorators", "_DimRange"),
    ("torch.distributed.tensor.placement_types", "Shard"),
    ("torch.distributed.tensor.placement_types", "_StridedShard"),
    ("torch.distributed.tensor.placement_types", "Partial"),
    ("torch.distributed.tensor.placement_types", "Replicate"),
    ("torch.distributed.tensor._dtensor_spec", "TensorMeta"),
    ("torch.distributed.tensor._dtensor_spec", "ShardOrderEntry"),
    ("torch.distributed.tensor._dtensor_spec", "DTensorSpec"),
    ("torch.distributed.device_mesh", "DeviceMesh"),
    ("torch.distributed._mesh_layout", "_FlatLayout"),
    ("torch.distributed._mesh_layout", "_MeshLayout"),
    ("torch.distributed.tensor", "DTensor"),
)


def _require_patched_torch():
    """Reject vulnerable releases and unverified prerelease version strings."""
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+[\w.-]+)?", str(torch.__version__))
    if match is None or tuple(map(int, match.groups())) < (2, 6, 0):
        raise RuntimeError("Restricted checkpoint loading requires PyTorch >= 2.6.0 final")


def _numpy_globals():
    """Fixed NumPy 1/2 spelling aliases; never import names from the checkpoint."""
    try:
        multiarray = importlib.import_module("numpy._core.multiarray")
    except ModuleNotFoundError:
        multiarray = importlib.import_module("numpy.core.multiarray")
    allowed = [np.ndarray, np.dtype]
    allowed.extend({type(np.dtype(kind)) for kind in _NUMERIC_DTYPES})
    for prefix in ("numpy.core.multiarray", "numpy._core.multiarray"):
        allowed.extend([
            (multiarray._reconstruct, prefix + "._reconstruct"),
            (multiarray.scalar, prefix + ".scalar"),
        ])
    return allowed


def _stock_torch_globals():
    """Resolve twelve reviewed stock objects, never an ambient-list snapshot.

    Only modules already imported by PyTorch are resolved. Importing Dynamo
    here for the first time would itself mutate the process-wide allowlist.
    Names alone are not trusted: membership below compares object identities.
    """
    approved = set()
    for module_name, object_name in _STOCK_TORCH_GLOBAL_NAMES:
        if module_name not in sys.modules:
            continue
        module = importlib.import_module(module_name)
        value = getattr(module, object_name, None)
        if value is not None:
            approved.add(value)
    return approved


def _validate_metadata(value, seen=None):
    """Reject object arrays and unexpected Python objects after safe decoding."""
    if type(value) in (type(None), bool, int, float, complex, str, bytes):
        return
    if type(value) in (torch.Tensor, torch.nn.Parameter, torch.device, torch.dtype):
        return
    if type(value) is np.ndarray or isinstance(value, (np.generic, np.dtype)):
        dtype = value if isinstance(value, np.dtype) else value.dtype
        if dtype.hasobject or dtype.kind not in "biufc":
            raise ValueError("Checkpoint NumPy metadata must have a numeric, non-object dtype")
        return
    if type(value) not in (dict, OrderedDict, list, tuple, torch.Size):
        raise ValueError("Checkpoint contains unsupported metadata type: " + type(value).__name__)
    if seen is None:
        seen = set()
    if id(value) in seen:
        return
    seen.add(id(value))
    if type(value) in (dict, OrderedDict):
        for key, item in value.items():
            _validate_metadata(key, seen)
            _validate_metadata(item, seen)
    else:
        for item in value:
            _validate_metadata(item, seen)


def load_checkpoint(path, *, map_location="cpu", allow_numpy=False):
    """Load a data-only checkpoint, without an unrestricted fallback.

    The optional NumPy route covers numeric legacy Chapter 4 fields and NumPy
    RNG state. Object/string arrays, application classes and full modules are
    not supported. Only the twelve reviewed stock Torch objects may already
    occur in the ambient allowlist; any application-added extra is rejected.

    This lock serializes this helper's scopes. PyTorch's allowlist is process-
    global, so other code must not change it concurrently. Restricted file
    loading provides no process isolation for an actively hostile service.
    """
    _require_patched_torch()
    if type(allow_numpy) is not bool:
        raise TypeError("allow_numpy must be a boolean")
    with _LOAD_LOCK:
        approved = _stock_torch_globals()
        ambient = torch.serialization.get_safe_globals()
        if any(not any(value is known for known in approved) for value in ambient):
            raise RuntimeError("Checkpoint loading rejects unreviewed ambient safe globals")
        allowed = _numpy_globals() if allow_numpy else []
        try:
            with torch.serialization.safe_globals(allowed):
                checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        except pickle.UnpicklingError as error:
            raise ValueError("Checkpoint rejected by restricted data-only loading") from error
    _validate_metadata(checkpoint)
    return checkpoint
