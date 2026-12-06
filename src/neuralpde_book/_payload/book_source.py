"""Strict local source-profile checks; no checkpoint or scientific authorization.

Only the current release label is accepted. Without WORKSPACE.json the manifest is
self-consistency evidence, not an independent trust anchor; release/pipeline
records must separately pin its SHA256. This is a standard-library-only helper.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Iterable

CURRENT_PROFILE = "book-publication-rc1-20261206"
RUNTIME_DIRS = frozenset({"data", "development", "logs", "reports", "results", "verification"})
CACHE_DIRS = frozenset({"__pycache__", ".pytest_cache"})
RUNTIME_FILES = frozenset({"CURRENT_TASK.json", "WORKSPACE.json", ".book-running.lock"})
MANIFEST_NAME = "PAYLOAD_MANIFEST.json"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def _read_object(path: Path) -> tuple[dict, bytes]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or unsafe source identity record: " + path.name)
    try:
        raw = path.read_bytes()
        record = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Unreadable source identity record: " + path.name) from error
    if not isinstance(record, dict):
        raise ValueError("Source identity record must be a JSON object: " + path.name)
    return record, raw


def _relative_name(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("Source manifest needs canonical relative POSIX paths")
    posix = PurePosixPath(value)
    if (posix.is_absolute() or PureWindowsPath(value).drive or posix.as_posix() != value
            or any(part in {".", ".."} or ":" in part for part in posix.parts)):
        raise ValueError("Unsafe source manifest path: " + value)
    if (not posix.parts or posix.parts[0] in RUNTIME_DIRS
            or CACHE_DIRS.intersection(posix.parts) or posix.suffix in {".pyc", ".pyo"}
            or value == MANIFEST_NAME or value in RUNTIME_FILES):
        raise ValueError("Runtime, cache, or self-referential file in source manifest: " + value)
    return value


def _walk_error(error):
    raise ValueError("Cannot inventory source directory") from error


def _source_names(root: Path) -> set[str]:
    names = set()
    for directory, children, files in os.walk(root, topdown=True, followlinks=False, onerror=_walk_error):
        folder = Path(directory)
        relative = folder.relative_to(root)
        for name in list(children):
            path = folder / name
            if path.is_symlink():
                raise ValueError("Unsafe source directory: " + path.relative_to(root).as_posix())
            if name in CACHE_DIRS or (not relative.parts and name in RUNTIME_DIRS):
                children.remove(name)
        for name in files:
            path = folder / name
            relative_path = path.relative_to(root)
            key = relative_path.as_posix()
            if (key == MANIFEST_NAME or key in RUNTIME_FILES
                    or CACHE_DIRS.intersection(relative_path.parts) or path.suffix in {".pyc", ".pyo"}):
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError("Unsafe source file: " + key)
            names.add(key)
    return names


def _workspace_identity(root: Path, manifest_sha256: str, source_count: int | None = None):
    marker = root / "WORKSPACE.json"
    if not marker.exists() and not marker.is_symlink():
        return None
    identity, raw = _read_object(marker)
    if identity.get("payload_sha256") != manifest_sha256:
        raise ValueError("Workspace manifest identity mismatch")
    if source_count is not None and "source_files" in identity:
        if type(identity["source_files"]) is not int or identity["source_files"] != source_count:
            raise ValueError("Workspace source-file inventory mismatch")
    return raw


def verify_current_profile(root: str | Path) -> dict | None:
    """Return the verified fresh profile, or None requiring the legacy checks.

    Missing manifest or missing identity key selects legacy exact RUNTIME
    verification at the caller. None is not success. Explicit old, null and
    unknown labels are rejected rather than treated as current-source permits.
    """
    unresolved_root = Path(root).expanduser().absolute()
    if unresolved_root.is_symlink() or not unresolved_root.is_dir():
        raise ValueError("Source root must be a real directory")
    root = unresolved_root.resolve()
    path = root / MANIFEST_NAME
    if not path.exists() and not path.is_symlink():
        marker = root / "WORKSPACE.json"
        if marker.exists() or marker.is_symlink():
            raise ValueError("Workspace marker requires its source manifest")
        return None
    record, raw = _read_object(path)
    digest = hashlib.sha256(raw).hexdigest()
    source_count = len(record["files"]) if isinstance(record.get("files"), dict) else None
    marker_bytes = _workspace_identity(root, digest, source_count)
    if "identity" not in record:
        return None
    if record["identity"] != CURRENT_PROFILE:
        raise ValueError("Unsupported current source profile")
    files = record.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Empty or invalid current source manifest")
    for name, expected in files.items():
        _relative_name(name)
        if not isinstance(expected, str) or _SHA256.fullmatch(expected) is None:
            raise ValueError("Invalid source SHA256: " + name)
    expected_names, actual_names = set(files), _source_names(root)
    if expected_names != actual_names:
        missing, unlisted = sorted(expected_names - actual_names), sorted(actual_names - expected_names)
        raise ValueError("Payload file set mismatch: missing=" + ",".join(missing[:10])
                         + "; unlisted=" + ",".join(unlisted[:10]))
    for name, expected in files.items():
        unresolved = root / name
        target = unresolved.resolve()
        if not target.is_relative_to(root) or unresolved.is_symlink() or not target.is_file():
            raise ValueError("Unsafe or missing source: " + name)
        if _sha(target) != expected:
            raise ValueError("Source identity mismatch: " + name)
    final_marker_bytes = _workspace_identity(root, digest, len(files))
    if final_marker_bytes != marker_bytes or path.is_symlink() or path.read_bytes() != raw:
        raise ValueError("Source identity records changed during verification")
    return {"identity": CURRENT_PROFILE, "files": dict(files), "payload_sha256": digest}


def require_profile_files(profile: dict, names: Iterable[str]) -> None:
    """Require explicitly named dependencies in an already verified profile."""
    if not isinstance(profile, dict) or profile.get("identity") != CURRENT_PROFILE:
        raise ValueError("Verified current source profile required")
    files = profile.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Verified current source inventory required")
    required = {_relative_name(name) for name in names}
    missing = required - set(files)
    if missing:
        raise ValueError("Current source profile omits dependency sources: " + ",".join(sorted(missing)))
