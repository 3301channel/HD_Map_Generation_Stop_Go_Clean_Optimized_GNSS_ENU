"""Verified reversible quarantine; never unlink or overwrite a raw capture.

The caller must prepare and validate the replacement recovery package before
calling quarantine_station. A durable receipt is written before the same-device
no-overwrite rename, so retrying after either side of a crash is idempotent.
"""
from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import uuid

try:
    from .policy import EvidenceError, sha256_file, validate_selection_provenance
except ImportError:
    from policy import EvidenceError, sha256_file, validate_selection_provenance


DEFAULT_ROOT = "/data/HD_Map_Generation_Stop_Go_Data"
DEFAULT_EXCLUDED_ROOT = "/data/HD_Map_Generation_Stop_Go_Excluded"


class QuarantineError(EvidenceError):
    """Quarantine cannot prove this operation is the expected reversible move."""


def _check(condition, message):
    if not condition:
        raise QuarantineError(message)


def _no_symlinks(path):
    """Reject symlinks in every existing ancestor, without first resolving them."""
    path = Path(path).absolute()
    for part in reversed((path, *path.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        _check(not stat.S_ISLNK(info.st_mode), f"symlink is not allowed: {part}")
    return path


def _fsync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_receipt(path, receipt):
    """Atomic durable journal write, owned by the caller's exclusive file lock."""
    _no_symlinks(path)
    temporary = path.parent / ("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(receipt, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_dir(path.parent)
    finally:
        # Only an incomplete journal temp file may be unlinked, never raw data.
        if temporary.exists():
            temporary.unlink()


def _rename_no_replace(source, destination):
    """Linux atomic directory rename with RENAME_NOREPLACE (no racy fallback)."""
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    _check(rename is not None, "atomic no-overwrite rename is unavailable on this platform")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        number = ctypes.get_errno()
        if number in (errno.EEXIST, errno.ENOTEMPTY):
            raise QuarantineError("quarantine destination already exists; nothing was overwritten")
        raise OSError(number, os.strerror(number), str(source), str(destination))


def _inventory(path, expected_storage):
    """Hash every file; reject unknown files, nested directories, and links."""
    _no_symlinks(path)
    _check(path.is_dir(), f"raw capture directory is missing: {path}")
    children = sorted(path.iterdir())
    _check({child.name for child in children} == set(expected_storage) | {"metadata.yaml"},
           "bag contains missing/unknown files; refusing to move a wider data directory")
    contents = {}
    for child in children:
        info = child.lstat()
        _check(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
               "bag files must be ordinary files without links")
        before = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        digest = sha256_file(child)
        after_info = child.lstat()
        after = (after_info.st_dev, after_info.st_ino, after_info.st_size,
                 after_info.st_mtime_ns, after_info.st_ctime_ns)
        _check(before == after, "raw capture changed during content verification")
        if child.name in expected_storage:
            _check(digest == expected_storage[child.name], f"raw MCAP content changed: {child.name}")
            with child.open("rb") as stream:
                magic = stream.read(8)
                stream.seek(-8, os.SEEK_END)
                trailer = stream.read(8)
            _check(magic == trailer == b"\x89MCAP0\r\n", "raw storage is not a complete MCAP file")
        contents[child.name] = {"sha256": digest, "size": info.st_size}
    return contents


def _stable_stat(path):
    info = path.stat(follow_symlinks=False)
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns


def quarantine_station(selection, root=DEFAULT_ROOT, excluded_root=DEFAULT_EXCLUDED_ROOT):
    """Move exactly one verified capture and return its durable recovery receipt.

    This is intentionally not a recursive deletion API. Raw and excluded roots
    must be separate and on the same filesystem. Repeated calls require the
    existing receipt and matching contents; no destination is ever overwritten.
    """
    expected_storage = validate_selection_provenance(selection)
    raw_root = _no_symlinks(root)
    excluded = _no_symlinks(excluded_root)
    source = _no_symlinks(selection["bag"])
    _check(raw_root.is_dir() and raw_root == raw_root.resolve(), "allowed raw root is missing or indirect")
    _check(excluded != raw_root and raw_root not in excluded.parents and excluded not in raw_root.parents,
           "raw and excluded roots must be separate")
    try:
        relative = source.relative_to(raw_root)
    except ValueError as exc:
        raise QuarantineError("selected bag is outside the allowed raw data root") from exc
    _check(len(relative.parts) == 2 and relative.parts[0] == selection["session"],
           "selected path is not one specific bag directly under its known session")
    _check(source.name not in {".", ".."} and source.parent.is_dir(), "invalid raw capture parent")
    identity = {"bag": str(source), "label": selection["label"],
                "expected_storage_sha256": expected_storage,
                "bag_content_sha256": selection["expected_bag_content_sha256"]}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    base = excluded / "auto_station_recovery"
    destination = base / selection["session"] / (source.name + "--" + identity_hash[:16])
    journal = base / ".receipts" / (identity_hash + ".json")
    _no_symlinks(destination)
    _no_symlinks(journal)
    journal.parent.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _no_symlinks(destination.parent)
    _check(source.parent.stat().st_dev == destination.parent.stat().st_dev,
           "quarantine is on another filesystem; copy/delete fallback is forbidden")
    lock = journal.with_suffix(".lock")
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        receipt = None
        if journal.exists():
            _no_symlinks(journal)
            receipt = json.loads(journal.read_text())
            _check(receipt.get("identity") == identity and receipt.get("destination") == str(destination)
                   and receipt.get("source") == str(source)
                   and receipt.get("status") in {"prepared", "quarantined"},
                   "existing quarantine receipt disagrees with selected identity")
        if destination.exists():
            _check(receipt is not None and not source.exists(),
                   "destination exists without a matching exclusive completed move")
            contents = _inventory(destination, expected_storage)
            _check(contents == receipt.get("verified_files"), "quarantined bag differs from its durable receipt")
            receipt.update(status="quarantined", recovered_after_crash=receipt["status"] == "prepared")
            _write_receipt(journal, receipt)
            return {**receipt, "idempotent": True}
        _check(source.exists(), "selected raw bag is absent and has no matching quarantine destination")
        _check(receipt is None or receipt["status"] == "prepared", "completed quarantine receipt has missing contents")
        before = _stable_stat(source)
        verified = _inventory(source, expected_storage)
        _check(_stable_stat(source) == before, "raw capture directory changed during verification")
        if receipt:
            _check(verified == receipt["verified_files"], "prepared raw bag changed before retry")
        else:
            receipt = {"schema_version": 1, "status": "prepared", "identity": identity,
                       "source": str(source), "destination": str(destination),
                       "receipt_path": str(journal), "run_id": selection["run_id"],
                       "label": selection["label"], "station_label": selection["label"],
                       "verified_files": verified, "selection": selection,
                       "reversible": True, "raw_data_deleted": False,
                       "restore": {"source": str(destination), "destination": str(source),
                                   "must_verify_receipt_contents": True, "must_not_overwrite": True}}
            _write_receipt(journal, receipt)
        _no_symlinks(source)
        _no_symlinks(destination)
        # Raw hashing can take time; refuse a changed decision or PCD even if
        # its manifests were valid at entry to this function.
        validate_selection_provenance(selection)
        _check(_stable_stat(source) == before, "raw capture changed after prepared receipt")
        _rename_no_replace(source, destination)
        _fsync_dir(source.parent)
        _fsync_dir(destination.parent)
        receipt.update(status="quarantined", recovered_after_crash=False)
        _write_receipt(journal, receipt)
        return {**receipt, "idempotent": False}
    finally:
        os.close(descriptor)
