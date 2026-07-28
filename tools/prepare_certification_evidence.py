#!/usr/bin/env python3
from __future__ import annotations

import argparse
from contextvars import ContextVar
from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any, Sequence

import yaml

from qwen36_repro.certification import (
    CertificationValidationError,
    validate_certification_host,
    validate_certification_supplemental,
    validate_workload_coverage,
)
from qwen36_repro.certification_io import (
    CertificationIOError,
    FileSnapshot,
    OutputTarget,
    PublishHooks,
    RootedRepository,
    atomic_write_json,
    canonical_json_bytes,
    close_descriptor,
    managed_descriptor,
    rename_noreplace,
    require_exclusive_publish_capability,
    verify_published_output,
)
from qwen36_repro.lockfile import (
    LockValidationError,
    ProfileSpec,
    ReleaseLock,
    load_lock,
)
from qwen36_repro.metrics import evaluate
from qwen36_repro.public_evidence import (
    PublicEvidenceError,
    assert_public_text,
)


MACHINE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
TOKEN_MACHINE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"hf_[A-Za-z0-9]{20,}|"
    r"ghp_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}"
    r")(?![A-Za-z0-9_])"
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PROFILE_NAMES = ("cache-on", "cache-off")
RUN_FILES = (
    "summary.json",
    "environment.json",
    "raw-results.json",
    "release-lock.yaml",
)

CANDIDATE_MAX_BYTES = 4 * 1024 * 1024
RUN_LOCK_MAX_BYTES = 4 * 1024 * 1024
RAW_RESULTS_MAX_BYTES = 32 * 1024 * 1024
JSON_ARTIFACT_MAX_BYTES = 2 * 1024 * 1024
LOCKED_FILE_MAX_BYTES = 2 * 1024 * 1024


class EvidenceError(ValueError):
    pass


@dataclass(frozen=True)
class FirstMachineCertification:
    machine_id: str
    hardware_fingerprint: str
    device_commitment: str
    raw_hashes: frozenset[str]


@dataclass(frozen=True)
class RunEvidence:
    profile: dict[str, str]
    fingerprint: str
    commitment: str
    protected_paths: frozenset[Path]
    run_relative: PurePosixPath
    run_identity: tuple[int, int]
    raw_results_sha256: str


_ACTIVE_REPOSITORY: ContextVar[RootedRepository | None] = ContextVar(
    "certification_evidence_repository",
    default=None,
)


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceError(f"{label} must be a JSON or YAML object")
    return value


def _repository() -> RootedRepository:
    repository = _ACTIVE_REPOSITORY.get()
    if repository is None:
        raise EvidenceError("repository access is unavailable")
    return repository


def _limit_for_label(label: str) -> int:
    if label == "candidate lock":
        return CANDIDATE_MAX_BYTES
    if label.endswith("raw-results.json"):
        return RAW_RESULTS_MAX_BYTES
    if label.endswith("release-lock.yaml"):
        return RUN_LOCK_MAX_BYTES
    if label.endswith("summary.json") or label.endswith(
        "environment.json"
    ):
        return JSON_ARTIFACT_MAX_BYTES
    return LOCKED_FILE_MAX_BYTES


def _read_snapshot(path: Path, label: str) -> FileSnapshot:
    try:
        return _repository().read_snapshot(
            path,
            label,
            _limit_for_label(label),
        )
    except CertificationIOError as error:
        raise EvidenceError(str(error)) from error


def _snapshot(
    path: Path,
    label: str,
    snapshots: dict[Path, FileSnapshot],
) -> FileSnapshot:
    if path not in snapshots:
        snapshots[path] = _read_snapshot(path, label)
    return snapshots[path]


def _existing_path(
    root: Path,
    value: Path,
    label: str,
    *,
    directory: bool = False,
) -> Path:
    del root
    repository = _repository()
    try:
        relative = repository.relative(value, label)
        if directory:
            _, descriptor, _ = repository.open_directory(relative, label)
            close_descriptor(descriptor)
        else:
            snapshot = repository.read_snapshot(
                relative,
                label,
                _limit_for_label(label),
            )
            del snapshot
    except CertificationIOError as error:
        raise EvidenceError(str(error)) from error
    return repository.root.joinpath(*relative.parts)


def _output_path(root: Path, value: Path) -> OutputTarget:
    del root
    try:
        return _repository().output_target(value)
    except CertificationIOError as error:
        if "must exist inside" in str(error):
            raise EvidenceError(
                "output parent must exist inside repository root"
            ) from error
        raise EvidenceError(str(error)) from error


def _load_json_object(
    snapshot: FileSnapshot,
    label: str,
) -> dict[str, Any]:
    try:
        value = json.loads(snapshot.data.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError) as error:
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
        RecursionError,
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
        raise EvidenceError(
            f"{label} must be a safe repository-relative path"
        )
    parsed = PurePosixPath(value)
    if not value or parsed.is_absolute() or ".." in parsed.parts:
        raise EvidenceError(
            f"{label} must be a safe repository-relative path"
        )
    return _existing_path(root, root.joinpath(*parsed.parts), label)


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


def _first_machine_certification(
    raw_lock: dict[str, Any],
) -> FirstMachineCertification:
    provenance = _mapping(
        raw_lock.get("provenance"),
        "candidate provenance",
    )
    entries = provenance.get("certification")
    if not isinstance(entries, list) or len(entries) != 1:
        raise EvidenceError(
            "candidate must contain exactly one first-machine "
            "certification"
        )
    entry = _mapping(entries[0], "first-machine certification")
    machine_id = entry.get("machine_id")
    hardware_fingerprint = entry.get(
        "hardware_fingerprint_sha256"
    )
    commitment = entry.get("device_identity_commitment_sha256")
    if (
        not isinstance(machine_id, str)
        or MACHINE_ID_RE.fullmatch(machine_id) is None
        or TOKEN_MACHINE_ID_RE.search(machine_id) is not None
    ):
        raise EvidenceError(
            "first-machine certification machine_id is invalid"
        )
    if (
        not isinstance(hardware_fingerprint, str)
        or SHA256_RE.fullmatch(hardware_fingerprint) is None
    ):
        raise EvidenceError(
            "first-machine certification hardware fingerprint is invalid"
        )
    if (
        not isinstance(commitment, str)
        or SHA256_RE.fullmatch(commitment) is None
    ):
        raise EvidenceError(
            "first-machine certification device commitment is invalid"
        )
    raw_profiles = _mapping(
        entry.get("profiles"),
        "first-machine certification profiles",
    )
    if set(raw_profiles) != set(PROFILE_NAMES):
        raise EvidenceError(
            "first-machine certification profiles are invalid"
        )
    raw_hashes: set[str] = set()
    for profile in PROFILE_NAMES:
        raw_profile = _mapping(
            raw_profiles[profile],
            f"first-machine certification {profile}",
        )
        raw_hash = raw_profile.get("raw_results_sha256")
        if (
            not isinstance(raw_hash, str)
            or SHA256_RE.fullmatch(raw_hash) is None
        ):
            raise EvidenceError(
                "first-machine certification raw results hash is invalid"
            )
        raw_hashes.add(raw_hash)
    if len(raw_hashes) != len(PROFILE_NAMES):
        raise EvidenceError(
            "first-machine certification raw results must be distinct"
        )
    return FirstMachineCertification(
        machine_id,
        hardware_fingerprint,
        commitment,
        frozenset(raw_hashes),
    )


def _assert_snapshot_public(
    snapshot: FileSnapshot,
    label: str,
) -> None:
    try:
        text = snapshot.data.decode("utf-8")
        assert_public_text(text, label)
    except (UnicodeError, PublicEvidenceError) as error:
        raise EvidenceError(
            f"{label} is not public-safe"
        ) from error


def _run_artifacts(
    root: Path,
    run_dir: Path,
    profile: str,
    release: str,
    candidate_lock_sha256: str,
    locked_hashes: dict[str, str],
    profile_spec: ProfileSpec,
    supplemental_reference: object | None,
    hardware: dict[str, Any],
    snapshots: dict[Path, FileSnapshot],
) -> RunEvidence:
    repository = _repository()
    try:
        run_relative, run_descriptor, run_identity = (
            repository.open_directory(run_dir, f"{profile} run")
        )
        close_descriptor(run_descriptor)
    except CertificationIOError as error:
        raise EvidenceError(str(error)) from error
    resolved_run = root.joinpath(*run_relative.parts)
    artifact_paths = {
        name: resolved_run / name for name in RUN_FILES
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
        raise EvidenceError(
            f"{profile} summary status must be REPRODUCED"
        )
    if summary.get("release") != release:
        raise EvidenceError(
            f"{profile} summary names the wrong release"
        )
    if summary.get("profile") != profile:
        raise EvidenceError(
            f"{profile} summary names the wrong profile"
        )

    _assert_snapshot_public(
        artifacts["environment.json"],
        f"{profile} environment",
    )
    environment = _load_json_object(
        artifacts["environment.json"],
        f"{profile} environment",
    )
    if environment.get("release") != release:
        raise EvidenceError(
            f"{profile} environment names the wrong release"
        )
    if environment.get("profile") != profile:
        raise EvidenceError(
            f"{profile} environment names the wrong profile"
        )
    host = _mapping(
        environment.get("host"),
        f"{profile} environment host",
    )
    if host.get("strict_ok") is not True:
        raise EvidenceError(f"{profile} host is not strict")
    if host.get("issues") != []:
        raise EvidenceError(
            f"{profile} host issues must be empty"
        )
    fingerprint = host.get("hardware_fingerprint_sha256")
    commitment = host.get(
        "device_identity_commitment_sha256"
    )
    if (
        not isinstance(fingerprint, str)
        or SHA256_RE.fullmatch(fingerprint) is None
    ):
        raise EvidenceError(
            f"{profile} host fingerprint is invalid"
        )
    if (
        not isinstance(commitment, str)
        or SHA256_RE.fullmatch(commitment) is None
    ):
        raise EvidenceError(
            f"{profile} host device commitment is invalid"
        )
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

    _assert_snapshot_public(
        artifacts["raw-results.json"],
        f"{profile} raw results",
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
    workload_snapshot = _snapshot(
        root.joinpath(*PurePosixPath(profile_spec.workload).parts),
        f"candidate {profile} workload",
        snapshots,
    )
    try:
        workload = yaml.safe_load(workload_snapshot.data.decode("utf-8"))
        validate_workload_coverage(workload, rows)
    except (
        UnicodeError,
        yaml.YAMLError,
        CertificationValidationError,
    ) as error:
        raise EvidenceError(
            f"{profile} raw results workload coverage is invalid"
        ) from error
    supplemental_workload: object | None = None
    if profile == "cache-on":
        if profile_spec.supplemental_workload is None:
            raise EvidenceError(
                "cache-on candidate supplemental workload is missing"
            )
        supplemental_snapshot = _snapshot(
            root.joinpath(
                *PurePosixPath(profile_spec.supplemental_workload).parts
            ),
            "candidate cache-on supplemental workload",
            snapshots,
        )
        try:
            supplemental_workload = yaml.safe_load(
                supplemental_snapshot.data.decode("utf-8")
            )
        except (UnicodeError, yaml.YAMLError) as error:
            raise EvidenceError(
                "cache-on supplemental workload is invalid"
            ) from error
    try:
        validate_certification_supplemental(
            profile,
            raw_results,
            supplemental_workload,
            supplemental_reference,
            profile_spec.tolerance,
            profile_spec.cv_limit,
        )
    except CertificationValidationError as error:
        raise EvidenceError(
            f"{profile} raw results supplemental coverage is invalid"
        ) from error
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
        RecursionError,
    ) as error:
        raise EvidenceError(
            f"{profile} raw results are invalid"
        ) from error
    if evaluation.status != "REPRODUCED":
        raise EvidenceError(
            f"{profile} raw results must evaluate as REPRODUCED"
        )

    return RunEvidence(
        profile={
            "status": "REPRODUCED",
            "raw_results": artifacts[
                "raw-results.json"
            ].relative.as_posix(),
            "environment": artifacts[
                "environment.json"
            ].relative.as_posix(),
            **locked_hashes,
        },
        fingerprint=fingerprint,
        commitment=commitment,
        protected_paths=frozenset(artifact_paths.values()),
        run_relative=run_relative,
        run_identity=run_identity,
        raw_results_sha256=artifacts["raw-results.json"].sha256,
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


def _revalidate_directories(
    directories: dict[PurePosixPath, tuple[int, int]],
) -> None:
    repository = _repository()
    for relative, expected_identity in directories.items():
        descriptor: int | None = None
        try:
            _, descriptor, identity = repository.open_directory(
                relative,
                "protected input directory",
            )
            with managed_descriptor(descriptor):
                if identity != expected_identity:
                    raise EvidenceError(
                        "protected input directory changed "
                        "during validation"
                    )
        except CertificationIOError as error:
            raise EvidenceError(str(error)) from error


def _close_fd(descriptor: int) -> None:
    close_descriptor(descriptor)


def _revalidate_output_parent(target: OutputTarget) -> None:
    descriptor: int | None = None
    try:
        _, descriptor, identity = _repository().open_directory(
            target.parent_relative,
            "output parent",
        )
    except CertificationIOError as error:
        raise EvidenceError(
            "output parent changed during validation"
        ) from error
    try:
        with managed_descriptor(descriptor):
            if identity != target.parent_identity:
                raise EvidenceError(
                    "output parent changed during validation"
                )
    except CertificationIOError as error:
        raise EvidenceError(str(error)) from error


_rename_noreplace = rename_noreplace
_verify_published_output = verify_published_output
_require_exclusive_publish_capability = (
    require_exclusive_publish_capability
)


def _atomic_write_json(
    target: OutputTarget,
    value: dict[str, object],
    protected_identities: set[tuple[int, int]],
    snapshots: dict[Path, FileSnapshot],
    protected_directories: dict[
        PurePosixPath,
        tuple[int, int],
    ],
) -> None:
    def revalidate() -> None:
        _revalidate_snapshots(snapshots)
        _revalidate_directories(protected_directories)
        _revalidate_output_parent(target)

    try:
        _require_exclusive_publish_capability(
            target.parent_descriptor
        )
        atomic_write_json(
            target,
            value,
            protected_identities,
            revalidate,
            PublishHooks(
                rename_noreplace=_rename_noreplace,
                verify_published=_verify_published_output,
                close_fd=_close_fd,
            ),
        )
    except CertificationIOError as error:
        raise EvidenceError(str(error)) from error


def _path_is_within(
    path: PurePosixPath,
    directory: PurePosixPath,
) -> bool:
    return (
        path == directory
        or path.parts[: len(directory.parts)] == directory.parts
    )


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
        repository = RootedRepository(repository_root)
    except CertificationIOError as error:
        raise EvidenceError(str(error)) from error
    token = _ACTIVE_REPOSITORY.set(repository)
    output_target: OutputTarget | None = None
    try:
        root = repository.root
        try:
            candidate_relative = repository.relative(
                candidate_lock,
                "candidate lock",
            )
        except CertificationIOError as error:
            raise EvidenceError(str(error)) from error
        candidate_path = root.joinpath(*candidate_relative.parts)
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
        raw_lock, loaded_lock = _load_candidate(
            candidate_snapshot
        )
        if raw_lock.get("release_state") != "candidate":
            raise EvidenceError(
                "candidate lock release_state must be candidate"
            )
        first_machine = _first_machine_certification(raw_lock)
        if machine_id == first_machine.machine_id:
            raise EvidenceError(
                "second machine_id must be distinct from first machine"
            )
        raw_profiles = _mapping(
            raw_lock.get("profiles"),
            "candidate profiles",
        )
        raw_hardware = _mapping(
            raw_lock.get("hardware"),
            "candidate hardware",
        )
        if set(raw_profiles) != set(PROFILE_NAMES):
            raise EvidenceError(
                "candidate profiles must contain exactly cache-on "
                "and cache-off"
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

        runs: dict[str, RunEvidence] = {}
        for name, run_dir in (
            ("cache-on", cache_on_run),
            ("cache-off", cache_off_run),
        ):
            runs[name] = _run_artifacts(
                root,
                run_dir,
                name,
                loaded_lock.release,
                candidate_snapshot.sha256,
                locked_values[name],
                loaded_lock.profiles[name],
                raw_profiles[name].get("supplemental_result"),
                raw_hardware,
                snapshots,
            )
            protected_paths.update(runs[name].protected_paths)

        protected_identities = {
            snapshots[path].identity for path in protected_paths
        }
        if output_target.exists:
            if output_target.is_symlink:
                if not output_target.symlink_target_exists:
                    raise EvidenceError(
                        "output must be a regular file"
                    )
                raise EvidenceError(
                    "output must not alias a protected input"
                )
            try:
                target_status = os.stat(
                    output_target.name,
                    dir_fd=output_target.parent_descriptor,
                    follow_symlinks=False,
                )
            except OSError as error:
                raise EvidenceError(
                    "unable to inspect output"
                ) from error
            target_identity = (
                target_status.st_dev,
                target_status.st_ino,
            )
            if target_identity in protected_identities:
                raise EvidenceError(
                    "output must not alias a protected input"
                )
            raise EvidenceError(
                "output must not already exist"
            )

        protected_directories = {
            run.run_relative: run.run_identity
            for run in runs.values()
        }
        candidate_directory = candidate_snapshot.relative.parent
        if candidate_directory.parts:
            try:
                (
                    _,
                    candidate_directory_fd,
                    candidate_directory_identity,
                ) = repository.open_directory(
                    candidate_directory,
                    "protected input directory",
                )
            except CertificationIOError as error:
                raise EvidenceError(str(error)) from error
            else:
                try:
                    close_descriptor(candidate_directory_fd)
                except CertificationIOError as error:
                    raise EvidenceError(str(error)) from error
            protected_directories[candidate_directory] = (
                candidate_directory_identity
            )
        output_parent_identity = output_target.parent_identity
        for directory, expected_identity in protected_directories.items():
            if _path_is_within(
                output_target.parent_relative,
                directory,
            ):
                raise EvidenceError(
                    "output must not be inside a protected input directory"
                )
            try:
                _, descriptor, identity = repository.open_directory(
                    directory,
                    "protected input directory",
                )
                with managed_descriptor(descriptor):
                    if identity == output_parent_identity:
                        raise EvidenceError(
                            "output must not be inside a protected "
                            "input directory"
                        )
                    if identity != expected_identity:
                        raise EvidenceError(
                            "protected input directory changed "
                            "during validation"
                        )
            except CertificationIOError as error:
                raise EvidenceError(str(error)) from error

        cache_on = runs["cache-on"]
        cache_off = runs["cache-off"]
        if cache_on.fingerprint != cache_off.fingerprint:
            raise EvidenceError(
                "hardware fingerprint must match across both profiles"
            )
        if cache_on.commitment != cache_off.commitment:
            raise EvidenceError(
                "device commitment must match across both profiles"
            )
        if cache_on.commitment == first_machine.device_commitment:
            raise EvidenceError(
                "second device commitment must be distinct from "
                "first machine"
            )
        second_hashes = {
            cache_on.raw_results_sha256,
            cache_off.raw_results_sha256,
        }
        if (
            len(second_hashes) != len(PROFILE_NAMES)
            or second_hashes & first_machine.raw_hashes
        ):
            raise EvidenceError(
                "raw results must be distinct across both machines "
                "and profiles"
            )

        document: dict[str, object] = {
            "schema_version": 1,
            "machine_id": machine_id,
            "release": loaded_lock.release,
            "image_ref": image_ref,
            "hardware_fingerprint_sha256": cache_on.fingerprint,
            "device_identity_commitment_sha256": cache_on.commitment,
            "independent_physical_machine_attested": True,
            "profiles": {
                name: runs[name].profile for name in PROFILE_NAMES
            },
        }
        try:
            assert_public_text(
                canonical_json_bytes(document).decode("utf-8"),
                "certification evidence",
            )
        except PublicEvidenceError as error:
            raise EvidenceError(
                "certification evidence is not public-safe"
            ) from error
        _atomic_write_json(
            output_target,
            document,
            protected_identities,
            snapshots,
            protected_directories,
        )
        output_target = None
        return document
    finally:
        if output_target is not None:
            output_target.close(suppress_errors=True)
        _ACTIVE_REPOSITORY.reset(token)
        repository.close(suppress_errors=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repository-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--candidate-lock",
        type=Path,
        required=True,
    )
    parser.add_argument("--machine-id", required=True)
    parser.add_argument(
        "--cache-on-run",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--cache-off-run",
        type=Path,
        required=True,
    )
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
