"""Explicit inference compatibility for byte-identical retained checkpoints.

Fresh checkpoints retain exact source matching. A historical mismatch is only
accepted for a pinned checkpoint hash, its complete recorded source identity,
and a verified current runtime profile. This does not authorize exact resume
or relabel a historical run as having trained with the repaired sources.
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Filled by the reproducible candidate finalizer after generating the profiles.
COMPATIBILITY_SHA256 = "b8dfbcc197003caf6a052e7980c3ac80b5d79eed9dba3ec9bdd94730e4c68c3b"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(identity):
    if not isinstance(identity, dict) or not identity:
        raise ValueError("Invalid checkpoint source identity")
    normalized = {}
    for key, value in identity.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("Invalid checkpoint source identity entry")
        key = key.replace("\\", "/")
        if key in normalized:
            raise ValueError("Ambiguous source identity paths")
        normalized[key] = value
    return normalized


def require_identity(recorded, current, profile, checkpoint):
    """Return the accepted provenance route, or raise on an unknown mismatch."""
    recorded, current = _canonical(recorded), _canonical(current)
    if recorded == current:
        return "exact-current-source"
    contract_path = ROOT / "CHECKPOINT_COMPATIBILITY.json"
    try:
        if _sha(contract_path) != COMPATIBILITY_SHA256:
            raise ValueError("Retained-checkpoint compatibility manifest changed")
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if contract["schema"] != "retained-inference-compatibility-v1":
            raise ValueError("Unsupported checkpoint compatibility schema")
        rule = contract["profiles"][profile]
        if current != _canonical(rule["current_identity"]):
            raise ValueError("Current runtime differs from the verified compatibility profile")
        # Optional support files are outside the historical identity functions.
        # The helper itself is anchored by PAYLOAD_MANIFEST, not by this JSON,
        # which avoids a circular helper/JSON hash dependency.
        for relative, expected in contract["support_sources"].items():
            unresolved = ROOT / relative
            path = unresolved.resolve()
            if not path.is_relative_to(ROOT) or unresolved.is_symlink() or not path.is_file():
                raise ValueError("Unsafe compatibility support source")
            if _sha(path) != expected:
                raise ValueError("Checkpoint compatibility support source changed")
        digest = _sha(checkpoint)
        for accepted in rule["retained"]:
            if recorded == _canonical(accepted["recorded_identity"]) and digest in accepted["checkpoint_sha256"]:
                return "verified-retained-inference"
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Missing or invalid retained-checkpoint compatibility profile") from error
    raise ValueError("Unknown checkpoint or source identity mismatch")
