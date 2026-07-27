#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import errno
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import stat
import sys
import tempfile
from typing import Any, Sequence

import yaml

from qwen36_repro.certification import (
    CertificationValidationError,
    validate_certification_host,
)
from qwen36_repro.lockfile import (
    LockValidationError,
    ProfileSpec,
    ReleaseLock,
    load_lock,
)
from qwen36_repro.metrics import evaluate


MACHINE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
TOKEN_MACHINE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"hf_[A-Za-z0-9]{20,}|"
    r"ghp_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}"
    r")(?![A-Za-z0-9_])"
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
PROFILE_NAMES = ("cache-on", "cache-off")
RUN_FILES = (
    "summary.json",
    "environment.json",
    "raw-results.json",
    "release-lock.yaml",
)


class EvidenceError(ValueError):
    pass


@dataclass(frozen=True)
class FileSnapshot:
    path: Path
    label: str
    data: bytes
    identity: tuple[int, int]
    size: int
    mtime_ns: int
    sha256: str


@dataclass(frozen=True)
class OutputTarget:
    path: Path
    parent: Path
    name: str
    parent_identity: tuple[int, int]
    existing_target: Path | None
    is_symlink: bool


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceError(f"{label} must be a JSON or YAML object")
    return value


def _path_from_root(root: Path, value: Path) -> Path:
    return value if value.is_absolute() else root / value


def _existing_path(
    root: Path,
    value: Path,
    label: str,
    *,
    directory: bool = False,
) -> Path:
    candidate = _path_from_root(root, value)
    if ".." in value.parts:
        raise EvidenceError(f"{label} must exist inside repository root")
    try:
        resolved = candidate.resolve(strict=True)
        relative = resolved.relative_to(root)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        raise EvidenceError(
            f"{label} must exist inside repository root"
        ) from error
    if CONTROL_CHAR_RE.search(relative.as_posix()):
        raise EvidenceError(
            f"{label} must use a safe repository-relative path"
        )
    if directory:
        if not resolved.is_dir():
            raise EvidenceError(f"{label} must be a directory")
    elif candidate.is_symlink() or not resolved.is_file():
        raise EvidenceError(f"{label} must be a regular file")
    return resolved


def _output_path(root: Path, value: Path) -> OutputTarget:
    candidate = _path_from_root(root, value)
    if ".." in value.parts:
        raise EvidenceError("output must stay inside repository root")
    try:
        parent = candidate.parent.resolve(strict=True)
        relative_parent = parent.relative_to(root)
        if CONTROL_CHAR_RE.search(
            (relative_parent / candidate.name).as_posix()
        ):
            raise EvidenceError(
                "output must use a safe repository-relative path"
            )
        is_symlink = candidate.is_symlink()
        if candidate.exists():
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)
            if not resolved.is_file():
                raise EvidenceError("output must be a regular file")
            existing_target: Path | None = resolved
        elif is_symlink:
            raise EvidenceError("output must be a regular file")
        else:
            existing_target = None
    except EvidenceError:
        raise
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        raise EvidenceError(
            "output parent must exist inside repository root"
        ) from error
    if not candidate.name or candidate.name in {".", ".."}:
        raise EvidenceError("output must name a file inside repository root")
    return OutputTarget(
        path=parent / candidate.name,
        parent=parent,
        name=candidate.name,
        parent_identity=_file_identity(parent, "output parent"),
        existing_target=existing_target,
        is_symlink=is_symlink,
    )


def _file_identity(path: Path, label: str) -> tuple[int, int]:
    try:
        status = path.stat()
    except OSError as error:
        raise EvidenceError(f"unable to inspect {label}") from error
    return status.st_dev, status.st_ino


def _directory_is_within(
    directory: Path,
    ancestor: Path,
    root: Path,
) -> bool:
    ancestor_identity = _file_identity(
        ancestor,
        "protected input directory",
    )
    root_identity = _file_identity(root, "repository root")
    current = directory
    while True:
        current_identity = _file_identity(current, "output parent")
        if current_identity == ancestor_identity:
            return True
        if current_identity == root_identity or current.parent == current:
            return False
        current = current.parent


def _read_snapshot(path: Path, label: str) -> FileSnapshot:
    descriptor: int | None = None
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise EvidenceError(f"{label} must be a regular file")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 8 * 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    except OSError as error:
        raise EvidenceError(f"unable to read {label}") from error
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
    data = b"".join(chunks)
    before_state = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    after_state = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if before_state != after_state or len(data) != after.st_size:
        raise EvidenceError(f"{label} changed while it was read")
    return FileSnapshot(
        path=path,
        label=label,
        data=data,
        identity=(after.st_dev, after.st_ino),
        size=after.st_size,
        mtime_ns=after.st_mtime_ns,
        sha256=sha256(data).hexdigest(),
    )


def _snapshot(
    path: Path,
    label: str,
    snapshots: dict[Path, FileSnapshot],
) -> FileSnapshot:
    if path not in snapshots:
        snapshots[path] = _read_snapshot(path, label)
    return snapshots[path]


def _load_json_object(
    snapshot: FileSnapshot,
    label: str,
) -> dict[str, Any]:
    try:
        value = json.loads(snapshot.data.decode("utf-8"))
    except (UnicodeError, ValueError) as error:
        raise EvidenceError(f"unable to read {label}") from error
    return _mapping(value, label)


def _load_candidate(
    snapshot: FileSnapshot,
) -> tuple[dict[str, Any], ReleaseLock]:
    temporary: Path | None = None
    try:
        raw = yaml.safe_load(snapshot.data.decode("utf-8"))
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(snapshot.data)
            temporary = Path(handle.name)
        lock = load_lock(temporary)
    except (
        OSError,
        UnicodeError,
        yaml.YAMLError,
        LockValidationError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
    ) as error:
        raise EvidenceError("candidate lock is invalid") from error
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return _mapping(raw, "candidate lock"), lock


def _locked_repository_file(
    root: Path,
    value: object,
    label: str,
) -> Path:
    if not isinstance(value, str):
        raise EvidenceError(f"{label} must be a safe repository-relative path")
    parsed = PurePosixPath(value)
    if not value or parsed.is_absolute() or ".." in parsed.parts:
        raise EvidenceError(f"{label} must be a safe repository-relative path")
    candidate = root.joinpath(*parsed.parts)
    return _existing_path(root, candidate, label)


def _locked_profile_values(
    root: Path,
    raw_profiles: dict[str, Any],
    snapshots: dict[Path, FileSnapshot],
) -> tuple[dict[str, dict[str, str]], set[Path]]:
    values: dict[str, dict[str, str]] = {}
    protected_paths: set[Path] = set()
    for name in PROFILE_NAMES:
        raw_profile = _mapping(
            raw_profiles[name],
            f"candidate profiles.{name}",
        )
        output_values: dict[str, str] = {}
        for path_field, hash_field, label in (
            ("profile", "profile_sha256", "profile"),
            ("compose_file", "compose_sha256", "compose"),
            ("workload", "workload_sha256", "workload"),
        ):
            locked_hash = raw_profile.get(hash_field)
            if (
                not isinstance(locked_hash, str)
                or SHA256_RE.fullmatch(locked_hash) is None
            ):
                raise EvidenceError(
                    f"candidate {name} {hash_field} is invalid"
                )
            path = _locked_repository_file(
                root,
                raw_profile.get(path_field),
                f"candidate {name} {label}",
            )
            file_snapshot = _snapshot(
                path,
                f"candidate {name} {label}",
                snapshots,
            )
            if file_snapshot.sha256 != locked_hash:
                raise EvidenceError(
                    f"candidate {name} {label} file has changed"
                )
            protected_paths.add(path)
            output_values[hash_field] = locked_hash
        if name == "cache-on":
            supplemental_hash = raw_profile.get(
                "supplemental_workload_sha256"
            )
            if (
                not isinstance(supplemental_hash, str)
                or SHA256_RE.fullmatch(supplemental_hash) is None
            ):
                raise EvidenceError(
                    "candidate cache-on supplemental workload SHA256 "
                    "is invalid"
                )
            supplemental_path = _locked_repository_file(
                root,
                raw_profile.get("supplemental_workload"),
                "candidate cache-on supplemental workload",
            )
            supplemental_snapshot = _snapshot(
                supplemental_path,
                "candidate cache-on supplemental workload",
                snapshots,
            )
            if supplemental_snapshot.sha256 != supplemental_hash:
                raise EvidenceError(
                    "candidate cache-on supplemental workload file "
                    "has changed"
                )
            protected_paths.add(supplemental_path)
        values[name] = output_values
    return values, protected_paths


def _run_artifacts(
    root: Path,
    run_dir: Path,
    profile: str,
    release: str,
    candidate_lock_sha256: str,
    locked_hashes: dict[str, str],
    profile_spec: ProfileSpec,
    hardware: dict[str, Any],
    snapshots: dict[Path, FileSnapshot],
) -> tuple[dict[str, str], str, str, set[Path], Path]:
    resolved_run = _existing_path(
        root,
        run_dir,
        f"{profile} run",
        directory=True,
    )
    artifact_paths = {
        name: _existing_path(
            root, resolved_run / name, f"{profile} run {name}"
        )
        for name in RUN_FILES
    }
    artifacts = {
        name: _snapshot(
            path,
            f"{profile} run {name}",
            snapshots,
        )
        for name, path in artifact_paths.items()
    }
    summary = _load_json_object(
        artifacts["summary.json"],
        f"{profile} summary",
    )
    if summary.get("status") != "REPRODUCED":
        raise EvidenceError(f"{profile} summary status must be REPRODUCED")
    if summary.get("release") != release:
        raise EvidenceError(f"{profile} summary names the wrong release")
    if summary.get("profile") != profile:
        raise EvidenceError(f"{profile} summary names the wrong profile")

    environment = _load_json_object(
        artifacts["environment.json"],
        f"{profile} environment",
    )
    if environment.get("release") != release:
        raise EvidenceError(f"{profile} environment names the wrong release")
    if environment.get("profile") != profile:
        raise EvidenceError(f"{profile} environment names the wrong profile")
    host = _mapping(environment.get("host"), f"{profile} environment host")
    if host.get("strict_ok") is not True:
        raise EvidenceError(f"{profile} host is not strict")
    if host.get("issues") != []:
        raise EvidenceError(f"{profile} host issues must be empty")
    fingerprint = host.get("hardware_fingerprint_sha256")
    if (
        not isinstance(fingerprint, str)
        or SHA256_RE.fullmatch(fingerprint) is None
    ):
        raise EvidenceError(f"{profile} host fingerprint is invalid")
    commitment = host.get("device_identity_commitment_sha256")
    if (
        not isinstance(commitment, str)
        or SHA256_RE.fullmatch(commitment) is None
    ):
        raise EvidenceError(f"{profile} host device commitment is invalid")
    try:
        validate_certification_host(
            host,
            hardware,
            fingerprint,
            commitment,
        )
    except CertificationValidationError as error:
        raise EvidenceError(
            f"{profile} host does not match candidate hardware"
        ) from error

    if (
        artifacts["release-lock.yaml"].sha256
        != candidate_lock_sha256
    ):
        raise EvidenceError(
            f"{profile} run release-lock does not match candidate lock"
        )

    raw_results = _load_json_object(
        artifacts["raw-results.json"],
        f"{profile} raw results",
    )
    core = raw_results.get("core")
    if (
        not isinstance(core, list)
        or not core
        or not all(isinstance(row, dict) for row in core)
    ):
        raise EvidenceError(
            f"{profile} raw results core must be a non-empty list of rows"
        )
    rows = [dict(row) for row in core]
    try:
        rounds = {int(row["round"]) for row in rows}
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise EvidenceError(
            f"{profile} raw results have invalid rounds"
        ) from error
    if rounds != {1, 2, 3}:
        raise EvidenceError(
            f"{profile} raw results require exactly three rounds"
        )
    try:
        evaluation = evaluate(
            rows,  # type: ignore[arg-type]
            profile_spec.reference,
            tolerance=profile_spec.tolerance,
            cv_limit=profile_spec.cv_limit,
        )
    except (
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        ZeroDivisionError,
    ) as error:
        raise EvidenceError(f"{profile} raw results are invalid") from error
    if evaluation.status != "REPRODUCED":
        raise EvidenceError(
            f"{profile} raw results must evaluate as REPRODUCED"
        )

    raw_relative = (
        artifacts["raw-results.json"].path.relative_to(root).as_posix()
    )
    environment_relative = (
        artifacts["environment.json"].path.relative_to(root).as_posix()
    )
    return (
        {
            "status": "REPRODUCED",
            "raw_results": raw_relative,
            "environment": environment_relative,
            **locked_hashes,
        },
        fingerprint,
        commitment,
        set(artifact_paths.values()),
        resolved_run,
    )


def _revalidate_snapshots(
    snapshots: dict[Path, FileSnapshot],
) -> None:
    for original in snapshots.values():
        current = _read_snapshot(original.path, original.label)
        if (
            current.identity != original.identity
            or current.size != original.size
            or current.mtime_ns != original.mtime_ns
            or current.sha256 != original.sha256
        ):
            raise EvidenceError(
                f"{original.label} changed during validation"
            )


def _close_fd(descriptor: int) -> None:
    os.close(descriptor)


def _status_identity(status: os.stat_result) -> tuple[int, int]:
    return status.st_dev, status.st_ino


def _isolate_name(
    parent_descriptor: int,
    name: str,
) -> str | None:
    for _attempt in range(100):
        isolated_name = (
            f".certification-abandoned-{secrets.token_hex(12)}"
        )
        try:
            _rename_noreplace(
                parent_descriptor,
                name,
                isolated_name,
            )
            return isolated_name
        except EvidenceError as error:
            if str(error) == "output must not already exist":
                continue
            return None
        except OSError:
            return None
    return None


def _remove_isolated_owned_output(
    parent_descriptor: int,
    temporary_descriptor: int,
    isolated_name: str,
    protected_identities: set[tuple[int, int]],
) -> bool:
    try:
        temporary_status = os.fstat(temporary_descriptor)
        isolated_status = os.stat(
            isolated_name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
    except OSError:
        return False
    temporary_identity = _status_identity(temporary_status)
    if (
        not stat.S_ISREG(temporary_status.st_mode)
        or not stat.S_ISREG(isolated_status.st_mode)
        or _status_identity(isolated_status) != temporary_identity
        or temporary_status.st_nlink != 1
        or isolated_status.st_nlink != 1
        or temporary_identity in protected_identities
    ):
        return False

    isolated_descriptor: int | None = None
    isolated_close_failed = False
    try:
        isolated_descriptor = os.open(
            isolated_name,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent_descriptor,
        )
        opened_status = os.fstat(isolated_descriptor)
        if (
            not stat.S_ISREG(opened_status.st_mode)
            or _status_identity(opened_status) != temporary_identity
            or opened_status.st_nlink != 1
        ):
            return False
    except OSError:
        return False
    finally:
        if isolated_descriptor is not None:
            try:
                os.close(isolated_descriptor)
            except OSError:
                isolated_close_failed = True
    if isolated_close_failed:
        return False

    # POSIX has no portable unlink-if-inode-matches primitive. Atomic
    # isolation plus an unpredictable name narrows the accepted boundary:
    # same-UID mutation between the checks above and unlinkat is out of
    # scope. Any substitution visible before this point stays quarantined.
    try:
        _unlink_relative(parent_descriptor, isolated_name)
    except OSError:
        return False
    try:
        os.fsync(parent_descriptor)
    except OSError:
        pass
    return True


def _verify_temporary_publication_identity(
    parent_descriptor: int,
    temporary_descriptor: int,
    temporary_name: str,
    protected_identities: set[tuple[int, int]],
) -> None:
    descriptor_status = os.fstat(temporary_descriptor)
    name_status = os.stat(
        temporary_name,
        dir_fd=parent_descriptor,
        follow_symlinks=False,
    )
    identity = _status_identity(descriptor_status)
    if (
        not stat.S_ISREG(descriptor_status.st_mode)
        or not stat.S_ISREG(name_status.st_mode)
        or _status_identity(name_status) != identity
        or descriptor_status.st_nlink != 1
        or name_status.st_nlink != 1
        or identity in protected_identities
    ):
        raise EvidenceError("output publication identity changed")


def _verify_published_output(
    parent_descriptor: int,
    temporary_descriptor: int,
    target_name: str,
    content: bytes,
    protected_identities: set[tuple[int, int]],
) -> None:
    temporary_status = os.fstat(temporary_descriptor)
    temporary_identity = _status_identity(temporary_status)
    destination_status = os.stat(
        target_name,
        dir_fd=parent_descriptor,
        follow_symlinks=False,
    )
    if (
        not stat.S_ISREG(temporary_status.st_mode)
        or not stat.S_ISREG(destination_status.st_mode)
        or _status_identity(destination_status) != temporary_identity
        or temporary_status.st_nlink != 1
        or destination_status.st_nlink != 1
        or temporary_identity in protected_identities
    ):
        raise EvidenceError("output publication identity changed")

    destination_descriptor: int | None = None
    try:
        destination_descriptor = os.open(
            target_name,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent_descriptor,
        )
        opened_status = os.fstat(destination_descriptor)
        if (
            not stat.S_ISREG(opened_status.st_mode)
            or _status_identity(opened_status) != temporary_identity
            or opened_status.st_nlink != 1
            or opened_status.st_size != len(content)
        ):
            raise EvidenceError("output publication identity changed")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(destination_descriptor, 8 * 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        published_content = b"".join(chunks)
        final_opened_status = os.fstat(destination_descriptor)
    finally:
        if destination_descriptor is not None:
            os.close(destination_descriptor)

    final_destination_status = os.stat(
        target_name,
        dir_fd=parent_descriptor,
        follow_symlinks=False,
    )
    if (
        _status_identity(final_opened_status) != temporary_identity
        or final_opened_status.st_nlink != 1
        or final_opened_status.st_size != len(content)
        or not stat.S_ISREG(final_destination_status.st_mode)
        or _status_identity(final_destination_status) != temporary_identity
        or final_destination_status.st_nlink != 1
        or published_content != content
        or sha256(published_content).digest() != sha256(content).digest()
    ):
        raise EvidenceError("published output verification failed")


def _rename_noreplace(
    parent_descriptor: int,
    source_name: str,
    destination_name: str,
) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    source = os.fsencode(source_name)
    destination = os.fsencode(destination_name)
    if sys.platform == "darwin":
        rename = library.renameatx_np
        rename.argtypes = (
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        rename.restype = ctypes.c_int
        result = rename(
            parent_descriptor,
            source,
            parent_descriptor,
            destination,
            0x00000004,
        )
    elif sys.platform.startswith("linux"):
        try:
            rename = library.renameat2
        except AttributeError as error:
            raise EvidenceError(
                "atomic no-clobber publication is unavailable"
            ) from error
        rename.argtypes = (
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        rename.restype = ctypes.c_int
        result = rename(
            parent_descriptor,
            source,
            parent_descriptor,
            destination,
            0x00000001,
        )
    else:
        raise EvidenceError(
            "atomic no-clobber publication is unavailable"
        )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in (errno.EEXIST, errno.ENOTEMPTY):
        raise EvidenceError("output must not already exist")
    raise OSError(error_number, "atomic output publication failed")


def _unlink_relative(
    parent_descriptor: int,
    name: str,
) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    unlink = library.unlinkat
    unlink.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    )
    unlink.restype = ctypes.c_int
    result = unlink(
        parent_descriptor,
        os.fsencode(name),
        0,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, "isolated output cleanup failed")


def _atomic_write_json(
    target: OutputTarget,
    value: dict[str, object],
    protected_identities: set[tuple[int, int]],
    snapshots: dict[Path, FileSnapshot],
) -> None:
    content = (
        json.dumps(value, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    parent_descriptor: int | None = None
    temporary_descriptor: int | None = None
    cleanup_temporary_descriptor: int | None = None
    temporary_name: str | None = None
    owned_temporary_identity: tuple[int, int] | None = None
    published = False
    try:
        parent_descriptor = os.open(
            target.parent,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0),
        )
        parent_status = os.fstat(parent_descriptor)
        if (
            (parent_status.st_dev, parent_status.st_ino)
            != target.parent_identity
        ):
            raise EvidenceError("output parent changed during validation")
        try:
            os.stat(
                target.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        else:
            raise EvidenceError("output must not already exist")

        for _attempt in range(100):
            temporary_name = (
                f".{target.name}.tmp-{secrets.token_hex(12)}"
            )
            try:
                temporary_descriptor = os.open(
                    temporary_name,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=parent_descriptor,
                )
                break
            except FileExistsError:
                continue
        if temporary_descriptor is None:
            raise EvidenceError("unable to create unique temporary output")
        temporary_status = os.fstat(temporary_descriptor)
        owned_temporary_identity = _status_identity(temporary_status)
        if (
            owned_temporary_identity in protected_identities
        ):
            raise EvidenceError(
                "temporary output must not alias a protected input"
            )

        offset = 0
        while offset < len(content):
            written = os.write(temporary_descriptor, content[offset:])
            if written <= 0:
                raise OSError("short output write")
            offset += written
        os.fsync(temporary_descriptor)

        _revalidate_snapshots(snapshots)
        _verify_temporary_publication_identity(
            parent_descriptor,
            temporary_descriptor,
            temporary_name,
            protected_identities,
        )
        _rename_noreplace(
            parent_descriptor,
            temporary_name,
            target.name,
        )
        published = True
        temporary_name = None
        _verify_published_output(
            parent_descriptor,
            temporary_descriptor,
            target.name,
            content,
            protected_identities,
        )
        os.fsync(parent_descriptor)
        cleanup_temporary_descriptor = os.dup(temporary_descriptor)
        _close_fd(temporary_descriptor)
        temporary_descriptor = None
        _close_fd(parent_descriptor)
        parent_descriptor = None
        os.close(cleanup_temporary_descriptor)
        cleanup_temporary_descriptor = None
    except (EvidenceError, OSError) as error:
        isolated_names: list[str] = []
        if parent_descriptor is not None:
            if published:
                isolated_name = _isolate_name(
                    parent_descriptor,
                    target.name,
                )
                if isolated_name is not None:
                    isolated_names.append(isolated_name)
            if temporary_name is not None:
                isolated_name = _isolate_name(
                    parent_descriptor,
                    temporary_name,
                )
                if isolated_name is not None:
                    isolated_names.append(isolated_name)
            validation_descriptor = (
                temporary_descriptor
                if temporary_descriptor is not None
                else cleanup_temporary_descriptor
            )
            if validation_descriptor is not None:
                isolated_names = [
                    name
                    for name in isolated_names
                    if not _remove_isolated_owned_output(
                        parent_descriptor,
                        validation_descriptor,
                        name,
                        protected_identities,
                    )
                ]
            try:
                os.fsync(parent_descriptor)
            except OSError:
                pass
        if temporary_descriptor is not None:
            try:
                os.close(temporary_descriptor)
            except OSError:
                pass
        if cleanup_temporary_descriptor is not None:
            try:
                os.close(cleanup_temporary_descriptor)
            except OSError:
                pass
        if parent_descriptor is not None:
            try:
                os.close(parent_descriptor)
            except OSError:
                pass
        if isolated_names:
            if isinstance(error, EvidenceError):
                raise EvidenceError(
                    f"{error}; rollback entry quarantined"
                ) from error
            raise EvidenceError(
                "unable to write output; rollback entry quarantined"
            ) from error
        if isinstance(error, EvidenceError):
            raise
        raise EvidenceError("unable to write output") from error


def prepare_evidence(
    *,
    repository_root: Path,
    candidate_lock: Path,
    machine_id: str,
    cache_on_run: Path,
    cache_off_run: Path,
    independent_physical_machine_attested: bool,
    output: Path,
) -> dict[str, object]:
    try:
        root = repository_root.resolve(strict=True)
    except (FileNotFoundError, OSError, RuntimeError) as error:
        raise EvidenceError("repository root must exist") from error
    if not root.is_dir():
        raise EvidenceError("repository root must be a directory")

    candidate_path = _existing_path(
        root,
        candidate_lock,
        "candidate lock",
    )
    output_target = _output_path(root, output)
    if (
        MACHINE_ID_RE.fullmatch(machine_id) is None
        or TOKEN_MACHINE_ID_RE.search(machine_id) is not None
    ):
        raise EvidenceError("machine_id is invalid")
    if independent_physical_machine_attested is not True:
        raise EvidenceError(
            "independent physical machine attestation is required"
        )

    snapshots: dict[Path, FileSnapshot] = {}
    candidate_snapshot = _snapshot(
        candidate_path,
        "candidate lock",
        snapshots,
    )
    raw_lock, loaded_lock = _load_candidate(candidate_snapshot)
    if raw_lock.get("release_state") != "candidate":
        raise EvidenceError("candidate lock release_state must be candidate")
    raw_profiles = _mapping(raw_lock.get("profiles"), "candidate profiles")
    raw_hardware = _mapping(raw_lock.get("hardware"), "candidate hardware")
    if set(raw_profiles) != set(PROFILE_NAMES):
        raise EvidenceError(
            "candidate profiles must contain exactly cache-on and cache-off"
        )

    image_refs = {
        loaded_lock.profiles[name].image.ref
        for name in PROFILE_NAMES
    }
    if len(image_refs) != 1:
        raise EvidenceError(
            "candidate profiles must use one common immutable image ref"
        )
    image_ref = image_refs.pop()
    locked_values, protected_paths = _locked_profile_values(
        root,
        raw_profiles,
        snapshots,
    )
    protected_paths.add(candidate_path)
    candidate_sha256 = candidate_snapshot.sha256

    profiles: dict[str, dict[str, str]] = {}
    identities: dict[str, tuple[str, str]] = {}
    protected_directories = {candidate_path.parent}
    for name, run_dir in (
        ("cache-on", cache_on_run),
        ("cache-off", cache_off_run),
    ):
        (
            profile_evidence,
            fingerprint,
            commitment,
            run_protected_paths,
            resolved_run,
        ) = _run_artifacts(
            root,
            run_dir,
            name,
            loaded_lock.release,
            candidate_sha256,
            locked_values[name],
            loaded_lock.profiles[name],
            raw_hardware,
            snapshots,
        )
        profiles[name] = profile_evidence
        identities[name] = (fingerprint, commitment)
        protected_paths.update(run_protected_paths)
        protected_directories.add(resolved_run)

    protected_identities = {
        snapshots[path].identity for path in protected_paths
    }
    if (
        output_target.existing_target is not None
        and _file_identity(output_target.existing_target, "output")
        in protected_identities
    ):
        raise EvidenceError("output must not alias a protected input")
    if output_target.existing_target is not None:
        raise EvidenceError("output must not already exist")
    for protected_directory in protected_directories:
        if _directory_is_within(
            output_target.parent,
            protected_directory,
            root,
        ):
            raise EvidenceError(
                "output must not be inside a protected input directory"
            )

    cache_on_identity = identities["cache-on"]
    cache_off_identity = identities["cache-off"]
    if cache_on_identity[0] != cache_off_identity[0]:
        raise EvidenceError(
            "hardware fingerprint must match across both profiles"
        )
    if cache_on_identity[1] != cache_off_identity[1]:
        raise EvidenceError(
            "device commitment must match across both profiles"
        )

    document: dict[str, object] = {
        "schema_version": 1,
        "machine_id": machine_id,
        "release": loaded_lock.release,
        "image_ref": image_ref,
        "hardware_fingerprint_sha256": cache_on_identity[0],
        "device_identity_commitment_sha256": cache_on_identity[1],
        "independent_physical_machine_attested": True,
        "profiles": profiles,
    }
    _atomic_write_json(
        output_target,
        document,
        protected_identities,
        snapshots,
    )
    return document


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--candidate-lock", type=Path, required=True)
    parser.add_argument("--machine-id", required=True)
    parser.add_argument("--cache-on-run", type=Path, required=True)
    parser.add_argument("--cache-off-run", type=Path, required=True)
    parser.add_argument(
        "--independent-physical-machine-attested",
        action="store_true",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        prepare_evidence(
            repository_root=args.repository_root,
            candidate_lock=args.candidate_lock,
            machine_id=args.machine_id,
            cache_on_run=args.cache_on_run,
            cache_off_run=args.cache_off_run,
            independent_physical_machine_attested=(
                args.independent_physical_machine_attested
            ),
            output=args.output,
        )
    except EvidenceError as error:
        parser.error(str(error))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
