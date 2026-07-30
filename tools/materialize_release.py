#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import date
from hashlib import sha256
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
from typing import Any

import yaml

from qwen36_repro.certification import (
    CertificationValidationError,
    validate_certification_host,
    validate_certification_supplemental,
    validate_workload_coverage,
)
from qwen36_repro.lockfile import (
    GB10_ACCELERATOR_PATTERN,
    HardwareSpec,
    LockValidationError,
    ReferenceSpec,
    load_lock,
    validate_strict_hardware_spec,
)
from qwen36_repro.metrics import evaluate
from qwen36_repro.public_evidence import (
    PublicEvidenceError,
    assert_public_text,
    load_and_assert_public_json,
)


def _load_sibling(name: str) -> Any:
    module_name = f"_qwen36_{name}"
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load required tool: {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_manifest_tool = _load_sibling("make_model_manifest")
ManifestError = _manifest_tool.ManifestError
compare_manifests = _manifest_tool.compare_manifests
load_manifest = _manifest_tool.load_manifest

_scanner = _load_sibling("scan_public_tree")
find_violations = _scanner.find_violations


COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
RELEASE_RE = re.compile(r"^v[0-9][0-9A-Za-z._-]*$")
GHCR_IMAGE_RE = re.compile(
    r"^ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$"
)
DIGEST_IMAGE_RE = re.compile(
    r"^[A-Za-z0-9._:/-]+@sha256:[0-9a-f]{64}$"
)
CANDIDATE_IDENTITY_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+)/[A-Za-z0-9_.-]+/"
    r"\.github/workflows/candidate\.yml@refs/heads/[A-Za-z0-9._/-]+$"
)
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
SUCCESS_STATUSES = {"REPRODUCED", "PERFORMANCE_PASS_BASELINE_DIVERGENCE"}
CONTROL_PLANE_FILES = (
    "pyproject.toml",
    "reproduce.sh",
    "benchmark/runner/client.py",
    "src/qwen36_repro/__init__.py",
    "src/qwen36_repro/cli.py",
    "src/qwen36_repro/download.py",
    "src/qwen36_repro/host.py",
    "src/qwen36_repro/image.py",
    "src/qwen36_repro/lockfile.py",
    "src/qwen36_repro/metrics.py",
    "src/qwen36_repro/report.py",
    "src/qwen36_repro/runtime.py",
    "src/qwen36_repro/server_state.py",
    "src/qwen36_repro/sources.py",
    "tools/capture_candidate_host.py",
    "tools/verify_final_release.py",
)


class MaterializationError(ValueError):
    pass


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise MaterializationError(f"{label} must be a mapping")
    return value


def _load_yaml(path: Path, label: str) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise MaterializationError(f"unable to read {label}: {path}") from error
    return _mapping(value, label)


def _load_yaml_with_sha(
    path: Path,
    label: str,
) -> tuple[dict[str, Any], str]:
    try:
        data = path.read_bytes()
        value = yaml.safe_load(data.decode("utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise MaterializationError(f"unable to read {label}: {path}") from error
    return _mapping(value, label), sha256(data).hexdigest()


def _load_locked_yaml(
    root: Path,
    value: object,
    expected_sha256: object,
    label: str,
) -> dict[str, Any]:
    _, path = _repository_path(root, value, label)
    document, actual_sha256 = _load_yaml_with_sha(path, label)
    if actual_sha256 != expected_sha256:
        raise MaterializationError(f"{label} hash mismatch")
    return document


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repository_path(root: Path, value: object, label: str) -> tuple[str, Path]:
    relative = str(value or "")
    parsed = PurePosixPath(relative)
    if (
        not relative
        or CONTROL_CHAR_RE.search(relative)
        or parsed.is_absolute()
        or ".." in parsed.parts
    ):
        raise MaterializationError(f"{label} must be a safe repository-relative path")
    path = root.joinpath(*parsed.parts)
    if path.is_symlink():
        raise MaterializationError(f"{label} must not be a symlink: {relative}")
    try:
        path.resolve(strict=True).relative_to(root)
    except (FileNotFoundError, ValueError) as error:
        raise MaterializationError(f"{label} is missing or leaves the repository") from error
    if not path.is_file():
        raise MaterializationError(f"{label} is not a regular file: {relative}")
    return parsed.as_posix(), path


def _assert_public_text(text: str, label: str) -> None:
    try:
        assert_public_text(text, label)
    except PublicEvidenceError as error:
        raise MaterializationError(str(error)) from error


def _read_json(
    path: Path,
    label: str,
    *,
    document_type: str | None = None,
) -> object:
    try:
        text = path.read_text(encoding="utf-8")
        return load_and_assert_public_json(
            text,
            label,
            document_type=document_type,
        )
    except PublicEvidenceError as error:
        raise MaterializationError(str(error)) from error
    except (OSError, json.JSONDecodeError) as error:
        raise MaterializationError(f"unable to read {label}: {path}") from error


def _signature(
    request: dict[str, Any],
    root: Path,
) -> tuple[dict[str, str], str, str]:
    image = _mapping(request.get("image"), "image")
    ref = str(image.get("ref", ""))
    if not GHCR_IMAGE_RE.fullmatch(ref):
        raise MaterializationError("image ref must be an immutable GHCR digest")
    identity = str(image.get("cosign_identity", ""))
    issuer = str(image.get("oidc_issuer", ""))
    identity_match = CANDIDATE_IDENTITY_RE.fullmatch(identity)
    image_owner = ref.removeprefix("ghcr.io/").split("/", 1)[0]
    if (
        identity_match is None
        or identity_match.group(1).lower() != image_owner
        or issuer != "https://token.actions.githubusercontent.com"
    ):
        raise MaterializationError(
            "Cosign identity must name the repository candidate workflow "
            "on a branch and use the GitHub OIDC issuer"
        )
    bundle_value = image.get("signature_bundle")
    if not bundle_value:
        raise MaterializationError("signature bundle is required")
    bundle_relative, bundle_path = _repository_path(
        root,
        bundle_value,
        "signature bundle",
    )
    bundle = _read_json(bundle_path, "signature bundle")
    if not isinstance(bundle, dict) or not bundle:
        raise MaterializationError("signature bundle must be a non-empty JSON object")
    return (
        {
            "ref": ref,
            "cosign_identity": identity,
            "oidc_issuer": issuer,
        },
        bundle_relative,
        _sha256_file(bundle_path),
    )


def _models(
    request: dict[str, Any],
    root: Path,
) -> tuple[dict[str, Any], list[str]]:
    raw_models = _mapping(request.get("models"), "models")
    if set(raw_models) != {"main", "draft"}:
        raise MaterializationError("models must contain exactly main and draft")
    locked: dict[str, Any] = {}
    checksum_paths: list[str] = []
    for name in ("main", "draft"):
        raw = _mapping(raw_models[name], f"models.{name}")
        directory = str(raw.get("directory", ""))
        has_local_manifest = raw.get("manifest") is not None
        has_legacy_manifests = raw.get("manifests") is not None
        if has_local_manifest == has_legacy_manifests:
            raise MaterializationError(
                f"models.{name} must contain exactly one of manifest or manifests"
            )
        loaded: dict[str, dict[str, Any]] = {}
        manifest_hashes: dict[str, str] = {}
        manifest_paths: dict[str, str] = {}
        if has_local_manifest:
            relative, path = _repository_path(
                root,
                raw["manifest"],
                f"models.{name}.manifest",
            )
            try:
                local_manifest = load_manifest(path)
            except ManifestError as error:
                raise MaterializationError(str(error)) from error
            if local_manifest["model"] != name:
                raise MaterializationError(f"local manifest has wrong model: {name}")
            if local_manifest["directory"] != directory:
                raise MaterializationError(f"local manifest has wrong directory: {name}")
            loaded["local"] = local_manifest
            checksum_paths.append(relative)
            manifest_hashes["local"] = _sha256_file(path)
            manifest_paths["local"] = relative
        else:
            manifests = _mapping(raw.get("manifests"), f"models.{name}.manifests")
            if set(manifests) != {"canonical", "huggingface", "modelscope"}:
                raise MaterializationError(
                    f"models.{name}.manifests must contain canonical and both public sources"
                )
            for source in ("canonical", "huggingface", "modelscope"):
                relative, path = _repository_path(
                    root,
                    manifests[source],
                    f"models.{name}.manifests.{source}",
                )
                try:
                    loaded[source] = load_manifest(path)
                except ManifestError as error:
                    raise MaterializationError(str(error)) from error
                if loaded[source]["model"] != name:
                    raise MaterializationError(
                        f"{source} manifest has wrong model: {name}"
                    )
                if loaded[source]["directory"] != directory:
                    raise MaterializationError(
                        f"{source} manifest has wrong directory: {name}"
                    )
                manifest_hashes[source] = _sha256_file(path)
                manifest_paths[source] = relative
                checksum_paths.append(relative)
            try:
                compare_manifests(loaded["canonical"], loaded["huggingface"])
                compare_manifests(loaded["canonical"], loaded["modelscope"])
            except ManifestError as error:
                raise MaterializationError(str(error)) from error

        raw_sources = _mapping(raw.get("sources"), f"models.{name}.sources")
        if set(raw_sources) != {"huggingface", "modelscope"}:
            raise MaterializationError(f"models.{name} requires both public sources")
        sources: dict[str, dict[str, str]] = {}
        for source in ("huggingface", "modelscope"):
            item = _mapping(raw_sources[source], f"models.{name}.sources.{source}")
            repo = str(item.get("repo", ""))
            revision = str(item.get("revision", ""))
            if not repo or not COMMIT_RE.fullmatch(revision):
                raise MaterializationError(
                    f"models.{name}.{source} requires a repository and 40-character revision"
                )
            sources[source] = {"repo": repo, "revision": revision}
        canonical = loaded["local"] if has_local_manifest else loaded["canonical"]
        locked[name] = {
            "directory": directory,
            "sources": sources,
            "files": canonical["files"],
            **(
                {
                    "manifest_sha256": manifest_hashes["local"],
                    "manifest_path": manifest_paths["local"],
                }
                if has_local_manifest
                else {
                    "manifest_sha256": manifest_hashes,
                    "manifest_paths": manifest_paths,
                }
            ),
        }
    return locked, checksum_paths


def _raw_rows(
    path: Path,
    profile: str,
    workload: object,
) -> list[dict[str, float]]:
    raw = _read_json(path, f"{profile} raw results")
    if isinstance(raw, dict):
        raw = raw.get("core")
    return _row_list(raw, profile, workload)


def _row_list(
    raw: object,
    profile: str,
    workload: object,
) -> list[dict[str, float]]:
    if not isinstance(raw, list) or not raw or not all(
        isinstance(item, dict) for item in raw
    ):
        raise MaterializationError(f"{profile} raw results must be a non-empty row list")
    rows = [dict(item) for item in raw]
    try:
        rounds = {int(item["round"]) for item in rows}
    except (KeyError, TypeError, ValueError) as error:
        raise MaterializationError(f"{profile} raw results have invalid rounds") from error
    if rounds != {1, 2, 3}:
        raise MaterializationError(f"{profile} raw results require exactly three rounds")
    try:
        validate_workload_coverage(workload, rows)
    except CertificationValidationError as error:
        raise MaterializationError(
            f"{profile} raw results workload coverage is invalid"
        ) from error
    return rows  # type: ignore[return-value]


def _certification_raw_rows(
    path: Path,
    profile: str,
    workload: object,
    supplemental_workload: object | None,
    supplemental_reference: object | None,
    tolerance: object,
    cv_limit: object,
) -> list[dict[str, float]]:
    raw = _read_json(path, f"{profile} raw results")
    if not isinstance(raw, dict):
        raise MaterializationError(
            f"{profile} certification raw results must be an object"
        )
    try:
        validate_certification_supplemental(
            profile,
            raw,
            supplemental_workload,
            supplemental_reference,
            tolerance,
            cv_limit,
        )
    except CertificationValidationError as error:
        raise MaterializationError(
            f"{profile} certification supplemental coverage is invalid"
        ) from error
    return _row_list(raw.get("core"), profile, workload)


def _reference(rows: list[dict[str, float]], profile: str) -> dict[str, float]:
    try:
        probe = evaluate(
            rows,
            ReferenceSpec(ttft_ms=1.0, prefill_tps=1.0, decode_tps=1.0),
            tolerance=0.05,
            cv_limit=0.03,
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise MaterializationError(f"invalid {profile} raw results: {error}") from error
    if probe.status == "INVALID_RUN":
        raise MaterializationError(f"{profile} reference is an INVALID_RUN")
    if any(value <= 0 for value in probe.medians.values()):
        raise MaterializationError(f"{profile} reference metrics must be positive")
    reference = ReferenceSpec(
        ttft_ms=probe.medians["ttft_ms"],
        prefill_tps=probe.medians["prefill_tps"],
        decode_tps=probe.medians["decode_tps"],
    )
    verification = evaluate(rows, reference, tolerance=0.05, cv_limit=0.03)
    if verification.status != "REPRODUCED":
        raise MaterializationError(
            f"{profile} reference could not reproduce itself: {verification.status}"
        )
    return {
        "ttft_ms": reference.ttft_ms,
        "prefill_tps": reference.prefill_tps,
        "decode_tps": reference.decode_tps,
    }


def _profiles(
    request: dict[str, Any],
    root: Path,
    image: dict[str, str],
) -> tuple[dict[str, Any], list[str], list[str]]:
    raw_profiles = _mapping(request.get("profiles"), "profiles")
    if set(raw_profiles) != {"cache-on", "cache-off"}:
        raise MaterializationError("profiles must contain cache-on and cache-off")
    locked: dict[str, Any] = {}
    checksum_paths: list[str] = []
    integrity_paths: list[str] = []
    for name in ("cache-on", "cache-off"):
        raw = _mapping(raw_profiles[name], f"profiles.{name}")
        profile_relative, profile_path = _repository_path(
            root,
            raw.get("profile"),
            f"profiles.{name}.profile",
        )
        profile_yaml = _load_yaml(profile_path, f"profiles.{name}.profile")
        if profile_yaml.get("profile") != name:
            raise MaterializationError(f"imported profile identity mismatch: {name}")
        compose_relative, compose_path = _repository_path(
            root,
            raw.get("compose_file"),
            f"profiles.{name}.compose_file",
        )
        workload_relative, workload_path = _repository_path(
            root,
            raw.get("workload"),
            f"profiles.{name}.workload",
        )
        workload, workload_sha256 = _load_yaml_with_sha(
            workload_path,
            f"profiles.{name}.workload",
        )
        raw_relative, raw_path = _repository_path(
            root,
            raw.get("raw_results"),
            f"profiles.{name}.raw_results",
        )
        profile_lock: dict[str, Any] = {
            "image": image,
            "compose_file": compose_relative,
            "health_url": "http://127.0.0.1:30000/health",
            "workload": workload_relative,
            "workload_sha256": workload_sha256,
            "reference": _reference(_raw_rows(raw_path, name, workload), name),
            "tolerance": 0.05,
            "cv_limit": 0.03,
            "profile_sha256": _sha256_file(profile_path),
            "compose_sha256": _sha256_file(compose_path),
            "raw_results_sha256": _sha256_file(raw_path),
            "raw_results": raw_relative,
        }
        checksum_paths.extend(
            (profile_relative, compose_relative, workload_relative, raw_relative)
        )
        integrity_paths.extend(
            (profile_relative, compose_relative, workload_relative)
        )
        supplemental = raw.get("supplemental_workload")
        supplemental_raw = raw.get("supplemental_raw_results")
        if name == "cache-on":
            supplemental_relative, supplemental_path = _repository_path(
                root,
                supplemental,
                "profiles.cache-on.supplemental_workload",
            )
            supplemental_workload, supplemental_workload_sha256 = _load_yaml_with_sha(
                supplemental_path,
                "profiles.cache-on.supplemental_workload",
            )
            profile_lock["supplemental_workload"] = supplemental_relative
            profile_lock["supplemental_workload_sha256"] = (
                supplemental_workload_sha256
            )
            supplemental_raw_relative, supplemental_raw_path = _repository_path(
                root,
                supplemental_raw,
                "profiles.cache-on.supplemental_raw_results",
            )
            profile_lock["supplemental_raw_results_sha256"] = _sha256_file(
                supplemental_raw_path
            )
            profile_lock["supplemental_raw_results"] = (
                supplemental_raw_relative
            )
            profile_lock["supplemental_result"] = _reference(
                _raw_rows(
                    supplemental_raw_path,
                    "cache-on supplemental",
                    supplemental_workload,
                ),
                "cache-on supplemental",
            )
            checksum_paths.extend(
                (supplemental_relative, supplemental_raw_relative)
            )
            integrity_paths.append(supplemental_relative)
        elif supplemental is not None or supplemental_raw is not None:
            raise MaterializationError(
                "cache-off cannot define supplemental workload evidence"
            )
        locked[name] = profile_lock
    return locked, checksum_paths, integrity_paths


def _integrity_files(root: Path, paths: list[str]) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for relative in sorted(set(paths)):
        normalized, path = _repository_path(
            root,
            relative,
            f"integrity file {relative}",
        )
        entries.append(
            {"path": normalized, "sha256": _sha256_file(path)}
        )
    return entries


def _evidence_manifest(
    root: Path,
    output: Path,
    source_paths: list[str],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    output_relative = output.relative_to(root).as_posix()
    source_to_destination: dict[str, str] = {}
    entries: dict[str, dict[str, Any]] = {}
    for value in sorted(set(source_paths)):
        relative, path = _repository_path(
            root,
            value,
            f"release evidence {value}",
        )
        digest = _sha256_file(path)
        basename = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            PurePosixPath(relative).name,
        ).strip("._-")
        if not basename:
            basename = "artifact"
        destination = (
            f"{output_relative}/evidence/{digest}-{basename}"
        )
        source_to_destination[relative] = destination
        entries.setdefault(
            destination,
            {
                "path": destination,
                "sha256": digest,
                "size": path.stat().st_size,
            },
        )
    return source_to_destination, [entries[path] for path in sorted(entries)]


def _copy_evidence(
    root: Path,
    stage: Path,
    output: Path,
    source_to_destination: dict[str, str],
) -> None:
    output_relative = PurePosixPath(output.relative_to(root).as_posix())
    for source_relative, destination_relative in sorted(
        source_to_destination.items()
    ):
        source = root.joinpath(*PurePosixPath(source_relative).parts)
        destination_posix = PurePosixPath(destination_relative)
        try:
            inside_output = destination_posix.relative_to(output_relative)
        except ValueError as error:
            raise MaterializationError(
                "release evidence destination leaves the output directory"
            ) from error
        destination = stage.joinpath(*inside_output.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if _sha256_file(destination) != _sha256_file(source):
                raise MaterializationError(
                    f"release evidence destination collision: {destination_relative}"
                )
            continue
        shutil.copyfile(source, destination)
        if _sha256_file(destination) != _sha256_file(source):
            raise MaterializationError(
                f"release evidence copy failed verification: {source_relative}"
            )


def _generated_evidence(
    root: Path,
    output: Path,
    basename: str,
    content: bytes,
) -> tuple[str, dict[str, Any]]:
    digest = sha256(content).hexdigest()
    safe_basename = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        basename,
    ).strip("._-")
    if not safe_basename:
        raise MaterializationError("generated evidence basename is invalid")
    output_relative = output.relative_to(root).as_posix()
    destination = (
        f"{output_relative}/evidence/{digest}-{safe_basename}"
    )
    return destination, {
        "path": destination,
        "sha256": digest,
        "size": len(content),
    }


def _write_generated_evidence(
    root: Path,
    stage: Path,
    output: Path,
    generated: dict[str, bytes],
) -> None:
    output_relative = PurePosixPath(output.relative_to(root).as_posix())
    for destination_relative, content in sorted(generated.items()):
        destination_posix = PurePosixPath(destination_relative)
        try:
            inside_output = destination_posix.relative_to(output_relative)
        except ValueError as error:
            raise MaterializationError(
                "generated evidence destination leaves the output directory"
            ) from error
        destination = stage.joinpath(*inside_output.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and destination.read_bytes() != content:
            raise MaterializationError(
                f"generated evidence destination collision: {destination_relative}"
            )
        destination.write_bytes(content)
        if _sha256_file(destination) != sha256(content).hexdigest():
            raise MaterializationError(
                f"generated evidence write failed verification: {destination_relative}"
            )


def _hardware(
    request: dict[str, Any],
    root: Path,
) -> tuple[dict[str, Any], str, str]:
    relative, path = _repository_path(
        root,
        request.get("hardware_fingerprint"),
        "hardware fingerprint",
    )
    raw = _load_yaml(path, "hardware fingerprint")
    if raw.get("schema_version") != 1:
        raise MaterializationError("hardware fingerprint schema_version must equal one")
    fingerprint = str(raw.get("fingerprint_sha256", ""))
    if not SHA256_RE.fullmatch(fingerprint):
        raise MaterializationError("hardware fingerprint SHA256 is invalid")
    required = (
        "os",
        "architecture",
        "accelerator_pattern",
        "driver_pattern",
        "kernel_pattern",
        "minimum_free_bytes",
        "cuda_version_pattern",
        "firmware_pattern",
        "minimum_memory_mib",
        "minimum_available_memory_bytes",
        "maximum_temperature_c",
        "require_nvidia_container_runtime",
        "power_supply_requirement",
        "device_identity_salt",
    )
    try:
        hardware = {key: raw[key] for key in required}
        for key in (
            "minimum_free_bytes",
            "minimum_memory_mib",
            "minimum_available_memory_bytes",
            "maximum_temperature_c",
        ):
            hardware[key] = int(hardware[key])
    except (KeyError, TypeError, ValueError) as error:
        raise MaterializationError("hardware fingerprint is incomplete") from error
    if hardware["os"] != "linux" or hardware["architecture"] != "arm64":
        raise MaterializationError("strict release hardware must be Linux ARM64")
    if hardware["accelerator_pattern"] != GB10_ACCELERATOR_PATTERN:
        raise MaterializationError(
            "strict release hardware must enforce the exact GB10 names"
        )
    if (
        any(
            hardware[key] < 1
            for key in (
                "minimum_free_bytes",
                "minimum_memory_mib",
                "minimum_available_memory_bytes",
                "maximum_temperature_c",
            )
        )
        or hardware["maximum_temperature_c"] > 100
        or hardware["require_nvidia_container_runtime"] is not True
        or not str(hardware["power_supply_requirement"]).strip()
        or not SHA256_RE.fullmatch(str(hardware["device_identity_salt"]))
    ):
        raise MaterializationError("strict hardware thresholds are invalid")
    for key in (
        "accelerator_pattern",
        "driver_pattern",
        "kernel_pattern",
        "cuda_version_pattern",
        "firmware_pattern",
    ):
        try:
            re.compile(str(hardware[key]))
        except re.error as error:
            raise MaterializationError(
                f"hardware fingerprint contains an invalid {key}"
            ) from error
    try:
        validate_strict_hardware_spec(HardwareSpec(**hardware))
    except (LockValidationError, TypeError) as error:
        raise MaterializationError(
            f"strict GB10 hardware contract is invalid: {error}"
        ) from error
    return hardware, relative, fingerprint


def _licenses(
    request: dict[str, Any],
    root: Path,
) -> list[str]:
    values = request.get("license_files")
    if not isinstance(values, list) or not values:
        raise MaterializationError("at least one license file is required")
    paths: list[str] = []
    for index, value in enumerate(values):
        relative, path = _repository_path(root, value, f"license_files[{index}]")
        if not path.read_text(encoding="utf-8").strip():
            raise MaterializationError(f"license file is empty: {relative}")
        paths.append(relative)
    required = {
        "LICENSE",
        "NOTICE",
        "docs/licenses.md",
        "docs/en/licenses.md",
        "docs/zh-CN/licenses.md",
    }
    missing = sorted(required.difference(paths))
    if missing:
        raise MaterializationError(
            "license_files must include " + ", ".join(missing)
        )
    return paths


def _provenance_bundle(path: Path) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise MaterializationError(
            f"unable to read provenance bundle: {path}"
        ) from error
    _assert_public_text(text, "provenance bundle")
    if not text.strip():
        raise MaterializationError("provenance bundle must not be empty")
    try:
        parsed = json.loads(text)
        entries = parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        try:
            entries = [
                json.loads(line)
                for line in text.splitlines()
                if line.strip()
            ]
        except json.JSONDecodeError as error:
            raise MaterializationError(
                "provenance bundle must be JSON or JSONL"
            ) from error
    if not entries or not all(
        isinstance(item, dict) and item for item in entries
    ):
        raise MaterializationError(
            "provenance bundle must contain non-empty JSON objects"
        )


def _supply_chain(
    request: dict[str, Any],
    root: Path,
) -> tuple[dict[str, dict[str, str]], list[str]]:
    raw = _mapping(request.get("supply_chain"), "supply_chain")
    required = {"sbom", "provenance_bundle", "vulnerability_report"}
    if set(raw) != required:
        raise MaterializationError(
            "supply_chain must contain sbom, provenance_bundle, and "
            "vulnerability_report"
        )

    sbom_relative, sbom_path = _repository_path(
        root,
        raw["sbom"],
        "supply_chain.sbom",
    )
    sbom = _mapping(
        _read_json(sbom_path, "SPDX SBOM", document_type="spdx"),
        "SPDX SBOM",
    )
    if (
        not str(sbom.get("spdxVersion", "")).startswith("SPDX-")
        or not isinstance(sbom.get("packages"), list)
        or not sbom["packages"]
    ):
        raise MaterializationError(
            "SPDX SBOM must declare an SPDX version and non-empty packages"
        )

    provenance_relative, provenance_path = _repository_path(
        root,
        raw["provenance_bundle"],
        "supply_chain.provenance_bundle",
    )
    _provenance_bundle(provenance_path)

    vulnerability_relative, vulnerability_path = _repository_path(
        root,
        raw["vulnerability_report"],
        "supply_chain.vulnerability_report",
    )
    vulnerability = _mapping(
        _read_json(
            vulnerability_path,
            "Grype vulnerability report",
            document_type="vulnerability",
        ),
        "Grype vulnerability report",
    )
    descriptor = _mapping(
        vulnerability.get("descriptor"),
        "Grype vulnerability report descriptor",
    )
    matches = vulnerability.get("matches")
    if str(descriptor.get("name", "")).lower() != "grype":
        raise MaterializationError(
            "vulnerability report must identify the Grype scanner"
        )
    if not isinstance(matches, list):
        raise MaterializationError(
            "Grype vulnerability report matches must be a list"
        )
    severe: list[str] = []
    for index, value in enumerate(matches):
        match = _mapping(value, f"vulnerability matches[{index}]")
        item = _mapping(
            match.get("vulnerability"),
            f"vulnerability matches[{index}].vulnerability",
        )
        if str(item.get("severity", "")).lower() in {"high", "critical"}:
            severe.append(str(item.get("id", f"match-{index}")))
    if severe:
        raise MaterializationError(
            "vulnerability report contains High/Critical findings: "
            + ", ".join(severe[:10])
        )

    locked = {
        "sbom": {
            "path": sbom_relative,
            "sha256": _sha256_file(sbom_path),
            "format": "spdx-json",
        },
        "provenance_bundle": {
            "path": provenance_relative,
            "sha256": _sha256_file(provenance_path),
            "format": "github-attestation-jsonl",
        },
        "vulnerability_report": {
            "path": vulnerability_relative,
            "sha256": _sha256_file(vulnerability_path),
            "format": "grype-json",
            "severity_cutoff": "high",
        },
    }
    return locked, [
        sbom_relative,
        provenance_relative,
        vulnerability_relative,
    ]


def _legal_review(
    request: dict[str, Any],
    root: Path,
    state: str,
    models: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    value = request.get("legal_review")
    if not value:
        if state == "final":
            raise MaterializationError(
                "final release requires a DFlash legal review"
            )
        return None, []

    relative, path = _repository_path(root, value, "legal review")
    raw = _load_yaml(path, "legal review")
    revisions = _mapping(raw.get("source_revisions"), "legal review revisions")
    expected_revisions = {
        source: models["draft"]["sources"][source]["revision"]
        for source in ("huggingface", "modelscope")
    }
    if set(revisions) != set(expected_revisions) or any(
        revisions[source] != expected_revisions[source]
        for source in expected_revisions
    ):
        raise MaterializationError(
            "legal review source revision does not match the locked DFlash model"
        )
    reviewed_at = str(raw.get("reviewed_at", ""))
    try:
        date.fromisoformat(reviewed_at)
    except ValueError as error:
        raise MaterializationError(
            "legal review reviewed_at must be an ISO date"
        ) from error
    reviewer = str(raw.get("reviewer", "")).strip()
    if (
        raw.get("schema_version") != 1
        or raw.get("component") != "Qwen3.6-35B-A3B-DFlash"
        or raw.get("decision") != "approved-upstream-download-only"
        or raw.get("redistribution_allowed") is not False
        or not reviewer
    ):
        raise MaterializationError(
            "legal review must approve upstream-download-only use without "
            "weight redistribution"
        )
    return (
        {
            "path": relative,
            "sha256": _sha256_file(path),
            "component": raw["component"],
            "source_revisions": expected_revisions,
            "decision": raw["decision"],
            "redistribution_allowed": False,
            "reviewed_at": reviewed_at,
            "reviewer": reviewer,
        },
        [relative],
    )


def _validate_certification_host(
    host: dict[str, Any],
    hardware: dict[str, Any],
    fingerprint: str,
    device_identity_commitment: str,
    label: str,
) -> None:
    try:
        validate_certification_host(
            host,
            hardware,
            fingerprint,
            device_identity_commitment,
        )
    except CertificationValidationError as error:
        raise MaterializationError(
            f"{label} does not match the locked GB10 hardware"
        ) from error


def _certification(
    request: dict[str, Any],
    root: Path,
    state: str,
    release: str,
    image_ref: str,
    locked_profiles: dict[str, Any],
    locked_hardware: dict[str, Any],
    hardware_fingerprint_sha256: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    values = request.get("certification_evidence", [])
    if not isinstance(values, list):
        raise MaterializationError("certification_evidence must be a list")
    evidence: list[dict[str, Any]] = []
    paths: list[str] = []
    machine_ids: set[str] = set()
    device_identities: set[str] = set()
    raw_result_hashes: set[str] = set()
    reference_fingerprint_seen = False
    for index, value in enumerate(values):
        relative, path = _repository_path(
            root,
            value,
            f"certification_evidence[{index}]",
        )
        raw = _read_json(path, f"certification evidence {index}")
        item = _mapping(raw, f"certification evidence {index}")
        machine_id = str(item.get("machine_id", ""))
        if item.get("schema_version") != 1:
            raise MaterializationError(
                "certification evidence schema_version must equal one"
            )
        if item.get("release") != release:
            raise MaterializationError(
                "certification evidence names the wrong release"
            )
        if item.get("image_ref") != image_ref:
            raise MaterializationError(
                "certification evidence image digest does not match"
            )
        machine_fingerprint = str(
            item.get("hardware_fingerprint_sha256", "")
        )
        if not SHA256_RE.fullmatch(machine_fingerprint):
            raise MaterializationError(
                "certification hardware fingerprint is invalid"
            )
        device_identity = str(
            item.get("device_identity_commitment_sha256", "")
        )
        if not SHA256_RE.fullmatch(device_identity):
            raise MaterializationError(
                "certification device identity commitment is invalid"
            )
        if item.get("independent_physical_machine_attested") is not True:
            raise MaterializationError(
                "certification requires a physical machine attestation"
            )
        evidence_profiles = _mapping(
            item.get("profiles"),
            "certification profiles",
        )
        if (
            not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", machine_id)
            or machine_id in machine_ids
        ):
            raise MaterializationError("certification machines must be distinct")
        if set(evidence_profiles) != {"cache-on", "cache-off"}:
            raise MaterializationError(
                "certification evidence must contain both profiles"
            )
        profile_evidence: dict[str, dict[str, str]] = {}
        for name in ("cache-on", "cache-off"):
            evidence_profile = _mapping(
                evidence_profiles[name],
                f"certification {name}",
            )
            locked_profile = locked_profiles[name]
            if evidence_profile.get("status") != "REPRODUCED":
                raise MaterializationError(
                    f"certification {machine_id} {name} must be REPRODUCED"
                )
            for field in (
                "profile_sha256",
                "compose_sha256",
                "workload_sha256",
            ):
                if evidence_profile.get(field) != locked_profile[field]:
                    raise MaterializationError(
                        f"certification {machine_id} {name} {field} does not match"
                    )
            raw_relative, raw_path = _repository_path(
                root,
                evidence_profile.get("raw_results"),
                f"certification {machine_id} {name} raw results",
            )
            workload = _load_locked_yaml(
                root,
                locked_profile.get("workload"),
                locked_profile.get("workload_sha256"),
                f"certification {machine_id} {name} workload",
            )
            supplemental_workload: object | None = None
            if name == "cache-on":
                supplemental_workload = _load_locked_yaml(
                    root,
                    locked_profile.get("supplemental_workload"),
                    locked_profile.get("supplemental_workload_sha256"),
                    f"certification {machine_id} cache-on supplemental workload",
                )
            rows = _certification_raw_rows(
                raw_path,
                name,
                workload,
                supplemental_workload,
                locked_profile.get("supplemental_result"),
                locked_profile.get("tolerance"),
                locked_profile.get("cv_limit"),
            )
            reference = locked_profile["reference"]
            evaluation = evaluate(
                rows,
                ReferenceSpec(
                    ttft_ms=float(reference["ttft_ms"]),
                    prefill_tps=float(reference["prefill_tps"]),
                    decode_tps=float(reference["decode_tps"]),
                ),
                tolerance=0.05,
                cv_limit=0.03,
            )
            if evaluation.status != "REPRODUCED":
                raise MaterializationError(
                    f"certification {machine_id} {name} did not reproduce: "
                    f"{evaluation.status}"
                )
            raw_sha = _sha256_file(raw_path)
            if raw_sha in raw_result_hashes:
                raise MaterializationError(
                    "certification machines must provide independent raw results"
                )
            raw_result_hashes.add(raw_sha)
            environment_relative, environment_path = _repository_path(
                root,
                evidence_profile.get("environment"),
                f"certification {machine_id} {name} environment",
            )
            environment = _mapping(
                _read_json(
                    environment_path,
                    f"certification {machine_id} {name} environment",
                ),
                f"certification {machine_id} {name} environment",
            )
            host = _mapping(
                environment.get("host"),
                f"certification {machine_id} {name} host",
            )
            if (
                environment.get("release") != release
                or environment.get("profile") != name
            ):
                raise MaterializationError(
                    f"certification {machine_id} {name} is not a strict environment"
                )
            _validate_certification_host(
                host,
                locked_hardware,
                machine_fingerprint,
                device_identity,
                f"certification {machine_id} {name} host environment",
            )
            paths.extend((raw_relative, environment_relative))
            profile_evidence[name] = {
                "status": "REPRODUCED",
                "raw_results_sha256": raw_sha,
                "raw_results": raw_relative,
                "environment_sha256": _sha256_file(environment_path),
                "environment": environment_relative,
                "profile_sha256": locked_profile["profile_sha256"],
                "compose_sha256": locked_profile["compose_sha256"],
                "workload_sha256": locked_profile["workload_sha256"],
            }
        machine_ids.add(machine_id)
        if device_identity in device_identities:
            raise MaterializationError(
                "certification requires distinct device identities"
            )
        device_identities.add(device_identity)
        reference_fingerprint_seen = (
            reference_fingerprint_seen
            or machine_fingerprint == hardware_fingerprint_sha256
        )
        evidence.append(
            {
                "machine_id": machine_id,
                "hardware_fingerprint_sha256": machine_fingerprint,
                "device_identity_commitment_sha256": device_identity,
                "independent_physical_machine_attested": True,
                "sha256": _sha256_file(path),
                "path": relative,
                "profiles": profile_evidence,
            }
        )
        paths.append(relative)
    if values and not reference_fingerprint_seen:
        raise MaterializationError(
            "certification must include the reference hardware fingerprint"
        )
    if state == "final" and len(machine_ids) < 2:
        raise MaterializationError("final release requires two distinct machines")
    return evidence, paths


def materialize_release(
    request_path: Path,
    repository_root: Path,
    output_dir: Path,
) -> dict[str, Path]:
    root = repository_root.resolve(strict=True)
    request = _load_yaml(request_path, "release request")
    _assert_public_text(
        request_path.read_text(encoding="utf-8"),
        "release request",
    )
    if request.get("schema_version") != 1:
        raise MaterializationError("release request schema_version must equal one")
    state = str(request.get("state", ""))
    if state not in {"candidate", "final"}:
        raise MaterializationError("release state must be candidate or final")
    release = str(request.get("release", ""))
    if not RELEASE_RE.fullmatch(release):
        raise MaterializationError("release version is invalid")
    git_commit = str(request.get("git_commit", ""))
    sglang_commit = str(request.get("sglang_commit", ""))
    if not COMMIT_RE.fullmatch(git_commit) or not COMMIT_RE.fullmatch(sglang_commit):
        raise MaterializationError("Git and SGLang commits must contain 40 hex characters")
    base_image = str(request.get("base_image", ""))
    if not DIGEST_IMAGE_RE.fullmatch(base_image):
        raise MaterializationError("base image must use an immutable digest")
    output = output_dir.resolve()
    try:
        output_relative = output.relative_to(root)
    except ValueError as error:
        raise MaterializationError(
            "output directory must be inside the repository"
        ) from error
    expected_final = root / "releases" / release
    if state == "final" and output != expected_final:
        raise MaterializationError(f"final output must be releases/{release}")
    if output.exists():
        raise MaterializationError("output directory must not already exist")

    image, signature_path, signature_sha = _signature(request, root)
    models, model_paths = _models(request, root)
    profiles, profile_paths, profile_integrity_paths = _profiles(
        request,
        root,
        image,
    )
    hardware, hardware_path, hardware_fingerprint_sha = _hardware(request, root)
    hardware_file_sha = _sha256_file(root / hardware_path)
    licenses = _licenses(request, root)
    supply_chain, supply_chain_paths = _supply_chain(request, root)
    legal_review, legal_review_paths = _legal_review(
        request,
        root,
        state,
        models,
    )
    certification, certification_paths = _certification(
        request,
        root,
        state,
        release,
        image["ref"],
        profiles,
        hardware,
        hardware_fingerprint_sha,
    )
    source_relative, source_path = _repository_path(
        root,
        request.get("container_source_manifest"),
        "container source manifest",
    )
    source_raw = _read_json(source_path, "container source manifest")
    if not isinstance(source_raw, dict) or source_raw.get("schema_version") != 1:
        raise MaterializationError("container source manifest schema_version must equal one")
    integrity_paths = [
        *CONTROL_PLANE_FILES,
        *profile_integrity_paths,
        source_relative,
    ]
    integrity_files = _integrity_files(root, integrity_paths)

    existing_violations = find_violations(root)
    if existing_violations:
        raise MaterializationError(
            "public tree safety scan failed: " + "; ".join(existing_violations[:3])
        )

    profile_evidence_paths = sorted(
        set(profile_paths).difference(profile_integrity_paths)
    )
    certification_document_paths = {
        machine["path"] for machine in certification
    }
    evidence_sources = [
        signature_path,
        *model_paths,
        *profile_evidence_paths,
        hardware_path,
        *supply_chain_paths,
        *legal_review_paths,
        *(
            path
            for path in certification_paths
            if path not in certification_document_paths
        ),
    ]
    evidence_destinations, persisted_evidence = _evidence_manifest(
        root,
        output,
        evidence_sources,
    )
    for artifact in supply_chain.values():
        artifact["path"] = evidence_destinations[artifact["path"]]
    if legal_review is not None:
        legal_review["path"] = evidence_destinations[legal_review["path"]]
    for model in models.values():
        if "manifest_path" in model:
            model["manifest_path"] = evidence_destinations[
                model["manifest_path"]
            ]
        else:
            model["manifest_paths"] = {
                source: evidence_destinations[path]
                for source, path in model["manifest_paths"].items()
            }
    for profile in profiles.values():
        profile["raw_results"] = evidence_destinations[
            profile["raw_results"]
        ]
        if "supplemental_raw_results" in profile:
            profile["supplemental_raw_results"] = evidence_destinations[
                profile["supplemental_raw_results"]
            ]
    generated_evidence: dict[str, bytes] = {}
    for machine in certification:
        for profile in machine["profiles"].values():
            profile["raw_results"] = evidence_destinations[
                profile["raw_results"]
            ]
            profile["environment"] = evidence_destinations[
                profile["environment"]
            ]
        normalized_document = {
            "schema_version": 1,
            "machine_id": machine["machine_id"],
            "release": release,
            "image_ref": image["ref"],
            "hardware_fingerprint_sha256": machine[
                "hardware_fingerprint_sha256"
            ],
            "device_identity_commitment_sha256": machine[
                "device_identity_commitment_sha256"
            ],
            "independent_physical_machine_attested": machine[
                "independent_physical_machine_attested"
            ],
            "profiles": machine["profiles"],
        }
        normalized_content = (
            json.dumps(
                normalized_document,
                sort_keys=True,
                indent=2,
            )
            + "\n"
        ).encode("utf-8")
        _assert_public_text(
            normalized_content.decode("utf-8"),
            f"certification {machine['machine_id']}",
        )
        destination, entry = _generated_evidence(
            root,
            output,
            f"{machine['machine_id']}-certification.json",
            normalized_content,
        )
        if destination in generated_evidence:
            raise MaterializationError(
                "certification machines generated duplicate evidence paths"
            )
        generated_evidence[destination] = normalized_content
        persisted_evidence.append(entry)
        machine["path"] = destination
        machine["sha256"] = entry["sha256"]
    persisted_evidence.sort(key=lambda item: item["path"])

    lock: dict[str, Any] = {
        "schema_version": 1,
        "release": release,
        "release_state": state,
        "provenance": {
            "git_commit": git_commit,
            "integrity": {"files": integrity_files},
            "base_image": base_image,
            "sglang_commit": sglang_commit,
            "container_source_manifest_sha256": _sha256_file(source_path),
            "signature_bundle_sha256": signature_sha,
            "signature_bundle": {
                "path": evidence_destinations[signature_path],
                "sha256": signature_sha,
            },
            "hardware_fingerprint_sha256": hardware_fingerprint_sha,
            "hardware_fingerprint": {
                "path": evidence_destinations[hardware_path],
                "sha256": hardware_file_sha,
                "fingerprint_sha256": hardware_fingerprint_sha,
            },
            "licenses": licenses,
            "supply_chain": supply_chain,
            "legal_review": legal_review,
            "certification": certification,
            "evidence": persisted_evidence,
        },
        "hardware": hardware,
        "models": models,
        "profiles": profiles,
    }
    rendered = yaml.safe_dump(
        lock,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    _assert_public_text(rendered, "rendered release lock")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent,
        prefix=f".{output.name}.staging-",
    ) as temporary_root:
        stage = Path(temporary_root) / "release"
        stage.mkdir()
        _copy_evidence(
            root,
            stage,
            output,
            evidence_destinations,
        )
        _write_generated_evidence(
            root,
            stage,
            output,
            generated_evidence,
        )
        lock_path = stage / "release-lock.yaml"
        lock_path.write_text(rendered, encoding="utf-8")
        load_lock(lock_path)

        checksum_entries = {
            relative: _sha256_file(root / relative)
            for relative in sorted(
                set(licenses + [source_relative] + integrity_paths)
            )
        }
        checksum_entries.update(
            {
                item["path"]: item["sha256"]
                for item in persisted_evidence
            }
        )
        lock_relative = (
            PurePosixPath(output_relative.as_posix()) / "release-lock.yaml"
        ).as_posix()
        checksum_lines = [
            f"{_sha256_file(lock_path)}  {lock_relative}",
            *(
                f"{digest}  {relative}"
                for relative, digest in sorted(checksum_entries.items())
            ),
        ]
        checksums_path = stage / "checksums.txt"
        checksums_path.write_text(
            "\n".join(checksum_lines) + "\n",
            encoding="utf-8",
        )
        stage.replace(output)

    return {
        "lock": output / "release-lock.yaml",
        "checksums": output / "checksums.txt",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        materialize_release(
            args.request,
            args.repository_root,
            args.output_dir,
        )
    except MaterializationError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
