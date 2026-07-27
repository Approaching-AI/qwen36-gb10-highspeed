#!/usr/bin/env python3
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any, Sequence

import yaml

from qwen36_repro.lockfile import (
    LockValidationError,
    ReleaseLock,
    load_lock,
)


MACHINE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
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


def _output_path(root: Path, value: Path) -> tuple[Path, Path, bool]:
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
            target = resolved
        elif is_symlink:
            raise EvidenceError("output must be a regular file")
        else:
            target = parent / candidate.name
    except EvidenceError:
        raise
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        raise EvidenceError(
            "output parent must exist inside repository root"
        ) from error
    if not candidate.name or candidate.name in {".", ".."}:
        raise EvidenceError("output must name a file inside repository root")
    return parent / candidate.name, target, is_symlink


def _sha256_file(path: Path) -> str:
    digest = sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise EvidenceError(f"unable to read required file: {path}") from error
    return digest.hexdigest()


def _file_identity(path: Path, label: str) -> tuple[int, int]:
    try:
        status = path.stat()
    except OSError as error:
        raise EvidenceError(f"unable to inspect {label}: {path}") from error
    return status.st_dev, status.st_ino


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EvidenceError(f"unable to read {label}: {path}") from error
    return _mapping(value, label)


def _load_candidate(path: Path) -> tuple[dict[str, Any], ReleaseLock]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        lock = load_lock(path)
    except (
        OSError,
        UnicodeError,
        yaml.YAMLError,
        LockValidationError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        raise EvidenceError(f"candidate lock is invalid: {path}") from error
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
            if _sha256_file(path) != locked_hash:
                raise EvidenceError(
                    f"candidate {name} {label} file has changed"
                )
            protected_paths.add(path)
            output_values[hash_field] = locked_hash
        values[name] = output_values
    return values, protected_paths


def _run_artifacts(
    root: Path,
    run_dir: Path,
    profile: str,
    release: str,
    candidate_lock_sha256: str,
    locked_hashes: dict[str, str],
) -> tuple[dict[str, str], str, str, set[Path]]:
    resolved_run = _existing_path(
        root,
        run_dir,
        f"{profile} run",
        directory=True,
    )
    artifacts = {
        name: _existing_path(
            root,
            resolved_run / name,
            f"{profile} run {name}",
        )
        for name in RUN_FILES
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

    if (
        _sha256_file(artifacts["release-lock.yaml"])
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
    if not isinstance(core, list) or not core:
        raise EvidenceError(
            f"{profile} raw results core must be a non-empty list"
        )

    raw_relative = artifacts["raw-results.json"].relative_to(root).as_posix()
    environment_relative = (
        artifacts["environment.json"].relative_to(root).as_posix()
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
        set(artifacts.values()),
    )


def _atomic_write_json(
    path: Path,
    value: dict[str, object],
    protected_identities: set[tuple[int, int]],
) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(value, handle, sort_keys=True, indent=2)
            handle.write("\n")
            temporary = Path(handle.name)
        if (
            _file_identity(temporary, "temporary output")
            in protected_identities
        ):
            raise EvidenceError(
                "temporary output must not alias a protected input"
            )
        temporary.replace(path)
    except (EvidenceError, OSError) as error:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        if isinstance(error, EvidenceError):
            raise
        raise EvidenceError(f"unable to write output: {path}") from error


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
    output_path, output_target, output_is_symlink = _output_path(root, output)
    if MACHINE_ID_RE.fullmatch(machine_id) is None:
        raise EvidenceError("machine_id is invalid")
    if independent_physical_machine_attested is not True:
        raise EvidenceError(
            "independent physical machine attestation is required"
        )

    raw_lock, loaded_lock = _load_candidate(candidate_path)
    if raw_lock.get("release_state") != "candidate":
        raise EvidenceError("candidate lock release_state must be candidate")
    raw_profiles = _mapping(raw_lock.get("profiles"), "candidate profiles")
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
    )
    protected_paths.add(candidate_path)
    candidate_sha256 = _sha256_file(candidate_path)

    profiles: dict[str, dict[str, str]] = {}
    identities: dict[str, tuple[str, str]] = {}
    for name, run_dir in (
        ("cache-on", cache_on_run),
        ("cache-off", cache_off_run),
    ):
        (
            profile_evidence,
            fingerprint,
            commitment,
            run_protected_paths,
        ) = _run_artifacts(
            root,
            run_dir,
            name,
            loaded_lock.release,
            candidate_sha256,
            locked_values[name],
        )
        profiles[name] = profile_evidence
        identities[name] = (fingerprint, commitment)
        protected_paths.update(run_protected_paths)

    protected_identities = {
        _file_identity(path, "protected input")
        for path in protected_paths
    }
    if (
        output_target.exists()
        and _file_identity(output_target, "output") in protected_identities
    ):
        raise EvidenceError("output must not alias a protected input")
    if output_is_symlink:
        raise EvidenceError("output must be a regular file")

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
    _atomic_write_json(output_path, document, protected_identities)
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
