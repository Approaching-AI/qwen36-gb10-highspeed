from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
from typing import Any

import yaml

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_RE = re.compile(r"^ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
GB10_ACCELERATOR_PATTERN = r"(?:NVIDIA GB10|DGX Spark)"
STRICT_MINIMUM_FREE_BYTES = 160_000_000_000
STRICT_MINIMUM_MEMORY_MIB = 120_000
STRICT_MINIMUM_AVAILABLE_MEMORY_BYTES = 80_000_000_000
STRICT_MAXIMUM_TEMPERATURE_C = 80
STRICT_POWER_SUPPLY_REQUIREMENT = "NVIDIA supplied 240W adapter"
STRICT_CUDA_VERSION = "13.0"
CANDIDATE_IDENTITY_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+)/[A-Za-z0-9_.-]+/"
    r"\.github/workflows/candidate\.yml@refs/heads/[A-Za-z0-9._/-]+$"
)


class LockValidationError(ValueError):
    pass


@dataclass(frozen=True)
class SourceSpec:
    repo: str
    revision: str


@dataclass(frozen=True)
class FileSpec:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelSpec:
    directory: str
    sources: dict[str, SourceSpec]
    files: tuple[FileSpec, ...]


@dataclass(frozen=True)
class ImageSpec:
    ref: str
    cosign_identity: str
    oidc_issuer: str


@dataclass(frozen=True)
class ReferenceSpec:
    ttft_ms: float
    prefill_tps: float
    decode_tps: float


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    image: ImageSpec
    compose_file: str
    health_url: str
    workload: str
    workload_sha256: str
    supplemental_workload: str | None
    supplemental_workload_sha256: str | None
    reference: ReferenceSpec
    tolerance: float
    cv_limit: float


@dataclass(frozen=True)
class HardwareSpec:
    os: str
    architecture: str
    accelerator_pattern: str
    driver_pattern: str
    kernel_pattern: str
    minimum_free_bytes: int
    cuda_version_pattern: str
    firmware_pattern: str
    minimum_memory_mib: int
    minimum_available_memory_bytes: int
    maximum_temperature_c: int
    require_nvidia_container_runtime: bool
    power_supply_requirement: str
    device_identity_salt: str


@dataclass(frozen=True)
class IntegrityFileSpec:
    path: str
    sha256: str


@dataclass(frozen=True)
class ProvenanceSpec:
    git_commit: str
    integrity_files: tuple[IntegrityFileSpec, ...]


@dataclass(frozen=True)
class ReleaseLock:
    schema_version: int
    release: str
    provenance: ProvenanceSpec
    hardware: HardwareSpec
    models: dict[str, ModelSpec]
    profiles: dict[str, ProfileSpec]


_REGEX_SPECIAL = frozenset(r".^$*+?{}[]\|()")


def exact_pattern_literal(pattern: str) -> str | None:
    literal: list[str] = []
    index = 0
    while index < len(pattern):
        character = pattern[index]
        if character == "\\":
            index += 1
            if index >= len(pattern) or pattern[index].isalnum():
                return None
            literal.append(pattern[index])
        elif character in _REGEX_SPECIAL:
            return None
        else:
            literal.append(character)
        index += 1
    value = "".join(literal)
    if not value or re.escape(value) != pattern:
        return None
    return value


def validate_strict_hardware_spec(hardware: HardwareSpec) -> None:
    if hardware.os != "linux" or hardware.architecture != "arm64":
        raise LockValidationError(
            "strict GB10 hardware must use Linux ARM64"
        )
    if hardware.accelerator_pattern != GB10_ACCELERATOR_PATTERN:
        raise LockValidationError(
            "accelerator_pattern must enforce the exact GB10 names"
        )
    if (
        hardware.minimum_free_bytes != STRICT_MINIMUM_FREE_BYTES
        or hardware.minimum_memory_mib != STRICT_MINIMUM_MEMORY_MIB
        or hardware.minimum_available_memory_bytes
        != STRICT_MINIMUM_AVAILABLE_MEMORY_BYTES
        or hardware.maximum_temperature_c != STRICT_MAXIMUM_TEMPERATURE_C
    ):
        raise LockValidationError(
            "strict GB10 hardware thresholds must not be weakened"
        )
    if not hardware.require_nvidia_container_runtime:
        raise LockValidationError(
            "strict GB10 release requires the NVIDIA container runtime"
        )
    if hardware.power_supply_requirement != STRICT_POWER_SUPPLY_REQUIREMENT:
        raise LockValidationError(
            "strict GB10 release requires the NVIDIA supplied 240W adapter"
        )
    if not SHA_RE.fullmatch(hardware.device_identity_salt):
        raise LockValidationError(
            "device_identity_salt must be a 64-character SHA256 value"
        )
    for pattern in (
        hardware.accelerator_pattern,
        hardware.driver_pattern,
        hardware.kernel_pattern,
        hardware.cuda_version_pattern,
        hardware.firmware_pattern,
    ):
        try:
            re.compile(pattern)
        except re.error as error:
            raise LockValidationError(
                f"invalid hardware pattern: {pattern}"
            ) from error
    exact_values = {
        name: exact_pattern_literal(pattern)
        for name, pattern in (
            ("driver", hardware.driver_pattern),
            ("kernel", hardware.kernel_pattern),
            ("CUDA", hardware.cuda_version_pattern),
            ("firmware", hardware.firmware_pattern),
        )
    }
    if any(value is None for value in exact_values.values()):
        raise LockValidationError(
            "strict GB10 driver, kernel, CUDA, and firmware patterns "
            "must be exact literals"
        )
    if re.fullmatch(
        r"580(?:\.[0-9]+)+",
        str(exact_values["driver"]),
    ) is None:
        raise LockValidationError(
            "strict GB10 driver must use the locked 580 series"
        )
    if exact_values["CUDA"] != STRICT_CUDA_VERSION:
        raise LockValidationError(
            "strict GB10 CUDA compatibility must equal 13.0"
        )


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise LockValidationError(f"{label} must be a mapping")
    return value


def _relative(path: str, label: str) -> str:
    parsed = PurePosixPath(path)
    if not path or parsed.is_absolute() or ".." in parsed.parts:
        raise LockValidationError(f"{label} must be a safe relative path")
    return path


def _hardware(raw: dict[str, Any]) -> HardwareSpec:
    hardware_raw = _mapping(raw.get("hardware"), "hardware")
    try:
        hardware = HardwareSpec(
            os=str(hardware_raw["os"]),
            architecture=str(hardware_raw["architecture"]),
            accelerator_pattern=str(hardware_raw["accelerator_pattern"]),
            driver_pattern=str(hardware_raw["driver_pattern"]),
            kernel_pattern=str(hardware_raw["kernel_pattern"]),
            minimum_free_bytes=int(hardware_raw["minimum_free_bytes"]),
            cuda_version_pattern=str(hardware_raw["cuda_version_pattern"]),
            firmware_pattern=str(hardware_raw["firmware_pattern"]),
            minimum_memory_mib=int(hardware_raw["minimum_memory_mib"]),
            minimum_available_memory_bytes=int(
                hardware_raw["minimum_available_memory_bytes"]
            ),
            maximum_temperature_c=int(hardware_raw["maximum_temperature_c"]),
            require_nvidia_container_runtime=(
                hardware_raw["require_nvidia_container_runtime"] is True
            ),
            power_supply_requirement=str(
                hardware_raw["power_supply_requirement"]
            ),
            device_identity_salt=str(hardware_raw["device_identity_salt"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise LockValidationError(
            "hardware strict preflight fields are incomplete or invalid"
        ) from error
    validate_strict_hardware_spec(hardware)
    return hardware


def _provenance(raw: dict[str, Any]) -> ProvenanceSpec:
    provenance_raw = _mapping(raw.get("provenance"), "provenance")
    git_commit = str(provenance_raw.get("git_commit", ""))
    if not COMMIT_RE.fullmatch(git_commit):
        raise LockValidationError(
            "provenance.git_commit must be a 40-character commit"
        )
    integrity_raw = _mapping(
        provenance_raw.get("integrity"),
        "provenance.integrity",
    )
    files_raw = integrity_raw.get("files")
    if not isinstance(files_raw, list) or not files_raw:
        raise LockValidationError(
            "provenance.integrity.files must be a non-empty list"
        )
    files: list[IntegrityFileSpec] = []
    for index, value in enumerate(files_raw):
        item = _mapping(
            value,
            f"provenance.integrity.files[{index}]",
        )
        path = _relative(
            str(item.get("path", "")),
            f"provenance.integrity.files[{index}].path",
        )
        digest = str(item.get("sha256", ""))
        if not SHA_RE.fullmatch(digest):
            raise LockValidationError(
                "provenance integrity SHA256 must contain 64 hex characters"
            )
        files.append(IntegrityFileSpec(path, digest))
    if len({item.path for item in files}) != len(files):
        raise LockValidationError(
            "provenance.integrity.files paths must be unique"
        )
    return ProvenanceSpec(git_commit, tuple(files))


def verify_release_files(lock: ReleaseLock, root: Path) -> None:
    repository_root = root.resolve(strict=True)
    for spec in lock.provenance.integrity_files:
        candidate = repository_root.joinpath(*PurePosixPath(spec.path).parts)
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(repository_root)
        except (FileNotFoundError, ValueError) as error:
            raise RuntimeError(
                f"release integrity mismatch: {spec.path} is missing or unsafe"
            ) from error
        if candidate.is_symlink() or not resolved.is_file():
            raise RuntimeError(
                f"release integrity mismatch: {spec.path} is not a regular file"
            )
        digest = sha256()
        with resolved.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != spec.sha256:
            raise RuntimeError(
                f"release integrity mismatch: {spec.path} has changed"
            )


def _models(raw: dict[str, Any]) -> dict[str, ModelSpec]:
    models_raw = _mapping(raw.get("models"), "models")
    if set(models_raw) != {"main", "draft"}:
        raise LockValidationError("models must contain exactly main and draft")

    models: dict[str, ModelSpec] = {}
    for model_name, value in models_raw.items():
        model_raw = _mapping(value, f"models.{model_name}")
        sources_raw = _mapping(
            model_raw.get("sources"), f"models.{model_name}.sources"
        )
        if set(sources_raw) != {"huggingface", "modelscope"}:
            raise LockValidationError(
                f"models.{model_name}.sources must contain both public sources"
            )
        sources: dict[str, SourceSpec] = {}
        for source_name, source_value in sources_raw.items():
            source_raw = _mapping(
                source_value, f"models.{model_name}.sources.{source_name}"
            )
            revision = str(source_raw["revision"])
            if not COMMIT_RE.fullmatch(revision):
                raise LockValidationError(
                    f"{source_name} revision must be a 40-character commit"
                )
            sources[source_name] = SourceSpec(str(source_raw["repo"]), revision)

        files = tuple(
            FileSpec(
                _relative(
                    str(item["path"]), f"models.{model_name}.files.path"
                ),
                int(item["size"]),
                str(item["sha256"]),
            )
            for item in model_raw["files"]
        )
        if not files or len({item.path for item in files}) != len(files):
            raise LockValidationError(
                f"models.{model_name}.files must be non-empty and unique"
            )
        if any(
            item.size < 0 or not SHA_RE.fullmatch(item.sha256) for item in files
        ):
            raise LockValidationError(
                f"models.{model_name}.files contains invalid size or SHA256"
            )
        models[model_name] = ModelSpec(
            _relative(str(model_raw["directory"]), "model directory"),
            sources,
            files,
        )
    return models


def _profiles(raw: dict[str, Any]) -> dict[str, ProfileSpec]:
    profiles_raw = _mapping(raw.get("profiles"), "profiles")
    if set(profiles_raw) != {"cache-on", "cache-off"}:
        raise LockValidationError(
            "profiles must contain exactly cache-on and cache-off"
        )

    profiles: dict[str, ProfileSpec] = {}
    for name, value in profiles_raw.items():
        profile_raw = _mapping(value, f"profiles.{name}")
        image_raw = _mapping(profile_raw["image"], f"profiles.{name}.image")
        image_ref = str(image_raw["ref"])
        if not IMAGE_RE.fullmatch(image_ref):
            raise LockValidationError(
                "image ref must be an immutable GHCR digest"
            )
        identity = str(image_raw.get("cosign_identity", ""))
        identity_match = CANDIDATE_IDENTITY_RE.fullmatch(identity)
        image_owner = image_ref.removeprefix("ghcr.io/").split("/", 1)[0]
        issuer = str(image_raw.get("oidc_issuer", ""))
        if (
            identity_match is None
            or identity_match.group(1).lower() != image_owner
            or issuer != "https://token.actions.githubusercontent.com"
        ):
            raise LockValidationError(
                "image signature must use the repository candidate workflow "
                "and GitHub OIDC issuer"
            )
        reference_raw = _mapping(
            profile_raw["reference"], f"profiles.{name}.reference"
        )
        reference = ReferenceSpec(
            *(float(reference_raw[key]) for key in (
                "ttft_ms",
                "prefill_tps",
                "decode_tps",
            ))
        )
        if min(
            reference.ttft_ms,
            reference.prefill_tps,
            reference.decode_tps,
        ) <= 0:
            raise LockValidationError("reference metrics must be positive")

        profile = ProfileSpec(
            name=name,
            image=ImageSpec(
                image_ref,
                identity,
                issuer,
            ),
            compose_file=_relative(
                str(profile_raw["compose_file"]), "compose_file"
            ),
            health_url=str(profile_raw["health_url"]),
            workload=_relative(str(profile_raw["workload"]), "workload"),
            workload_sha256=str(profile_raw["workload_sha256"]),
            supplemental_workload=(
                _relative(
                    str(profile_raw["supplemental_workload"]),
                    "supplemental_workload",
                )
                if "supplemental_workload" in profile_raw
                else None
            ),
            supplemental_workload_sha256=(
                str(profile_raw["supplemental_workload_sha256"])
                if "supplemental_workload_sha256" in profile_raw
                else None
            ),
            reference=reference,
            tolerance=float(profile_raw["tolerance"]),
            cv_limit=float(profile_raw["cv_limit"]),
        )
        if profile.tolerance != 0.05 or profile.cv_limit != 0.03:
            raise LockValidationError(
                "release tolerance must be 0.05 and cv_limit must be 0.03"
            )
        if not SHA_RE.fullmatch(profile.workload_sha256):
            raise LockValidationError("workload_sha256 must be a SHA256")
        if name == "cache-on":
            if profile.supplemental_workload is None or not SHA_RE.fullmatch(
                profile.supplemental_workload_sha256 or ""
            ):
                raise LockValidationError(
                    "cache-on must lock the supplemental cache-hit workload"
                )
        elif profile.supplemental_workload is not None:
            raise LockValidationError(
                "cache-off must not define a cache-hit workload"
            )
        profiles[name] = profile
    return profiles


def load_lock(path: Path) -> ReleaseLock:
    raw = _mapping(
        yaml.safe_load(path.read_text(encoding="utf-8")), "lock"
    )
    if raw.get("schema_version") != 1:
        raise LockValidationError("schema_version must equal 1")
    return ReleaseLock(
        schema_version=1,
        release=str(raw["release"]),
        provenance=_provenance(raw),
        hardware=_hardware(raw),
        models=_models(raw),
        profiles=_profiles(raw),
    )
