"""A declared finite smooth family containing the existing Chapter 4 instance.

Tensor sine modes 1..4 plus (8,8); coefficients have L2 mass 1/4 I.
This is a linear spectral-Galerkin validation family, not the original
semilinear legacy benchmark and not arbitrary-field generalization.
Only train and validation data are generated. No held-out test is created.

Book/code notation:
Book 4.4.2: 17-mode sine coefficients represent f, yd, y, u. EIGENVALUES are positive Laplacian eigenvalues, not multipliers; ALPHA is the physical control penalty.
"""

import hashlib
import numpy as np

ALPHA = 1e-3
MODES = np.array([(i, j) for i in range(1, 5) for j in range(1, 5)] + [(8, 8)], dtype=int)
EIGENVALUES = np.pi**2 * (MODES**2).sum(1)
_FIELDS = ("f", "yd", "rhs", "state", "y", "u", "p")


def basis(x):
    return np.sin(np.pi * x[:, 0:1] * MODES[:, 0]) * np.sin(np.pi * x[:, 1:2] * MODES[:, 1])


def kkt(f, yd):
    y = (ALPHA * EIGENVALUES * f + yd) / (1 + ALPHA * EIGENVALUES**2)
    u = (EIGENVALUES * yd - f) / (1 + ALPHA * EIGENVALUES**2)
    return y, u, -ALPHA * u


def generate(role, count, seed=0):
    if role not in ("train", "validation") or type(count) is not int or count < 1:
        raise ValueError("only explicit train/validation splits are supported")
    rng = np.random.default_rng(
        np.random.SeedSequence([20261025, 444, seed, 1 if role == "train" else 2])
    )
    d = len(MODES)
    f0 = np.zeros(d)
    yd0 = np.zeros(d)
    f0[0] = 2 * np.pi**2
    f0[-1] = 1 / (ALPHA * EIGENVALUES[-1])
    yd0[0] = 1
    yd0[-1] = -1
    f = f0 + 0.5 * rng.standard_normal((count, d))
    yd = yd0 + 0.15 * rng.standard_normal((count, d))
    rhs = f0 + 4 * rng.standard_normal((count, d))
    y, u, p = kkt(f, yd)
    values = dict(f=f, yd=yd, y=y, u=u, p=p, rhs=rhs, state=rhs / EIGENVALUES)
    for key, value in values.items():
        if value.shape != (count, d) or not np.isfinite(value).all():
            raise ValueError("invalid generated " + key)
    values["ids"] = np.array([f"{role}:{seed}:{i}" for i in range(count)])
    return values


def _checked_split(split):
    try:
        ids = np.asarray(split["ids"])
        fields = {key: np.asarray(split[key]) for key in _FIELDS}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("incomplete modal data schema") from exc
    if ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "US":
        raise ValueError("sample ids must be a nonempty vector of strings")
    ids = ids.astype(str)
    if np.any(np.char.strip(ids) == "") or len(set(ids)) != len(ids):
        raise ValueError("sample ids must be nonempty and unique")
    for key, value in fields.items():
        if (
            value.shape != (len(ids), len(MODES))
            or value.dtype.kind not in "fiu"
            or not np.isfinite(value).all()
        ):
            raise ValueError("invalid modal field " + key)
    return ids, fields


def validate(train, val):
    """Validate complete state/KKT data and return legacy *input* fingerprints.

    The train/validation row hashes intentionally cover only f, yd and rhs,
    preserving existing config/checkpoint data_hashes. Use data_identity() for
    an identity that also covers labels and sample ids.
    """
    splits = [_checked_split(split) for split in (train, val)]
    if set(splits[0][0]) & set(splits[1][0]):
        raise ValueError("overlapping sample ids")
    hashes, samples = [], []
    for ids, split in splits:
        hh, keys = [], []
        for i in range(len(ids)):
            row = np.concatenate([split[k][i] for k in ("f", "yd", "rhs")])
            hh.append(hashlib.sha256(row.tobytes()).hexdigest())
            # Compare numerical inputs independently of dtype and signed zero;
            # the returned byte fingerprints retain their historical meaning.
            keys.append(tuple(v for key in ("f", "yd", "rhs") for v in split[key][i].tolist()))
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate samples")
        hashes.append(hh)
        samples.append(set(keys))
        y, u, p = split["y"], split["u"], split["p"]
        if not all(
            np.allclose(a, 0, atol=1e-11, rtol=0)
            for a in (
                EIGENVALUES * y - u - split["f"],
                EIGENVALUES * p - y + split["yd"],
                ALPHA * u + p,
            )
        ):
            raise ValueError("nonconverged KKT labels")
        if not np.allclose(EIGENVALUES * split["state"], split["rhs"], atol=1e-11, rtol=0):
            raise ValueError("inconsistent state labels")
    if samples[0] & samples[1]:
        raise ValueError("train/validation data overlap")
    return dict(train=hashes[0], validation=hashes[1])


def data_identity(train, val):
    """Return a versioned SHA-256 identity of all validated inputs/labels/ids.

    Field names, dtypes and dimensions frame the array bytes, and length-prefixed
    UTF-8 ids preserve row order. This is separate from legacy input hashes.
    """
    validate(train, val)
    result = {"schema": "ch04-modal-data-v1"}
    for name, split in (("train", train), ("validation", val)):
        ids, fields = _checked_split(split)
        digest = hashlib.sha256(b"ch04-modal-data-v1\0")
        for key, value in fields.items():
            digest.update(f"{key}:{value.dtype.str}:{value.shape}\0".encode("ascii"))
            digest.update(value.tobytes(order="C"))
        digest.update(b"ids\0")
        for sample_id in ids:
            encoded = sample_id.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        result[name] = digest.hexdigest()
    return result
