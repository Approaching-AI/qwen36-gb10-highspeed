#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import date
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

import yaml

from qwen36_repro.certification import (
    CertificationValidationError,
    validate_workload_coverage,
    validate_certification_supplemental,
)
from qwen36_repro.lockfile import (
    LockValidationError,
    ReferenceSpec,
    load_lock,
    verify_release_files,
)
from qwen36_repro.metrics import evaluate


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
RELEASE_RE = re.compile(r"^v[0-9][0-9A-Za-z._-]*$")
BASE_IMAGE_RE = re.compile(
    r"^[A-Za-z0-9._:/-]+@sha256:[0-9a-f]{64}$"
)
MACHINE_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


class FinalReleaseVerificationError(ValueError):
    pass


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FinalReleaseVerificationError(f"{label} must be a mapping")
    return value


def _load_yaml(path: Path, label: str) -> dict[str, Any]:
    try:
        return _mapping(
            yaml.safe_load(path.read_text(encoding="utf-8")),
            label,
        )
    except (OSError, yaml.YAMLError) as error:
        raise FinalReleaseVerificationError(
            f"unable to read {label}: {path}"
        ) from error


def _load_locked_yaml(
    root: Path,
    value: object,
    expected_sha256: object,
    label: str,
) -> tuple[str, dict[str, Any]]:
    relative, path = _safe_file(root, value, label)
    digest = _require_sha(expected_sha256, f"{label}.sha256")
    try:
        data = path.read_bytes()
        document = _mapping(yaml.safe_load(data.decode("utf-8")), label)
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise FinalReleaseVerificationError(
            f"unable to read {label}: {path}"
        ) from error
    if sha256(data).hexdigest() != digest:
        raise FinalReleaseVerificationError(f"{label} hash mismatch")
    return relative, document


def _load_json(path: Path, label: str) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise FinalReleaseVerificationError(
            f"unable to read {label}: {path}"
        ) from error


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_file(root: Path, value: object, label: str) -> tuple[str, Path]:
    relative = str(value or "")
    parsed = PurePosixPath(relative)
    if CONTROL_CHAR_RE.search(relative):
        raise FinalReleaseVerificationError(
            f"{label} must not contain a control character"
        )
    if not relative or parsed.is_absolute() or ".." in parsed.parts:
        raise FinalReleaseVerificationError(
            f"{label} must be a safe repository-relative path"
        )
    candidate = root.joinpath(*parsed.parts)
    current = root
    for part in parsed.parts:
        current = current / part
        if current.is_symlink():
            raise FinalReleaseVerificationError(
                f"{label} must not traverse a symlink: {relative}"
            )
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
    except (FileNotFoundError, ValueError) as error:
        raise FinalReleaseVerificationError(
            f"{label} is missing or leaves the repository: {relative}"
        ) from error
    if not resolved.is_file():
        raise FinalReleaseVerificationError(
            f"{label} is not a regular file: {relative}"
        )
    return parsed.as_posix(), resolved


def _require_sha(value: object, label: str) -> str:
    digest = str(value or "")
    if not SHA256_RE.fullmatch(digest):
        raise FinalReleaseVerificationError(f"{label} must be a SHA256")
    return digest


def _evidence(
    provenance: dict[str, Any],
    root: Path,
    release: str,
) -> dict[str, dict[str, Any]]:
    values = provenance.get("evidence")
    if not isinstance(values, list) or not values:
        raise FinalReleaseVerificationError(
            "final release evidence must be a non-empty list"
        )
    prefix = f"releases/{release}/evidence/"
    result: dict[str, dict[str, Any]] = {}
    for index, value in enumerate(values):
        item = _mapping(value, f"release evidence[{index}]")
        path, resolved = _safe_file(
            root,
            item.get("path"),
            f"release evidence[{index}]",
        )
        if not path.startswith(prefix):
            raise FinalReleaseVerificationError(
                "release evidence must remain inside the versioned evidence directory"
            )
        digest = _require_sha(
            item.get("sha256"),
            f"release evidence[{index}].sha256",
        )
        try:
            size = int(item.get("size"))
        except (TypeError, ValueError) as error:
            raise FinalReleaseVerificationError(
                f"release evidence[{index}].size must be an integer"
            ) from error
        if path in result:
            raise FinalReleaseVerificationError(
                f"release evidence path is duplicated: {path}"
            )
        if _sha256_file(resolved) != digest or resolved.stat().st_size != size:
            raise FinalReleaseVerificationError(
                f"release evidence hash or size mismatch: {path}"
            )
        if not PurePosixPath(path).name.startswith(f"{digest}-"):
            raise FinalReleaseVerificationError(
                f"release evidence filename is not content addressed: {path}"
            )
        result[path] = {"path": path, "sha256": digest, "size": size}
    return result


def _artifact(
    value: object,
    label: str,
    evidence: dict[str, dict[str, Any]],
    used: set[str],
) -> tuple[dict[str, Any], Path]:
    item = _mapping(value, label)
    path = str(item.get("path", ""))
    digest = _require_sha(item.get("sha256"), f"{label}.sha256")
    if path not in evidence or evidence[path]["sha256"] != digest:
        raise FinalReleaseVerificationError(
            f"{label} is not bound to the release evidence manifest"
        )
    used.add(path)
    return item, Path(path)


def _rows(
    path: Path,
    label: str,
    workload: object,
) -> list[dict[str, float]]:
    raw = _load_json(path, label)
    if isinstance(raw, dict):
        raw = raw.get("core")
    return _row_list(raw, label, workload)


def _row_list(
    raw: object,
    label: str,
    workload: object,
) -> list[dict[str, float]]:
    if not isinstance(raw, list) or not raw or not all(
        isinstance(item, dict) for item in raw
    ):
        raise FinalReleaseVerificationError(
            f"{label} must contain a non-empty row list"
        )
    try:
        rounds = {int(item["round"]) for item in raw}
    except (KeyError, TypeError, ValueError) as error:
        raise FinalReleaseVerificationError(
            f"{label} contains invalid rounds"
        ) from error
    if rounds != {1, 2, 3}:
        raise FinalReleaseVerificationError(
            f"{label} must contain exactly rounds 1, 2, and 3"
        )
    try:
        validate_workload_coverage(workload, raw)
    except CertificationValidationError as error:
        raise FinalReleaseVerificationError(
            f"{label} workload coverage is invalid"
        ) from error
    return [dict(item) for item in raw]  # type: ignore[return-value]


def _certification_rows(
    path: Path,
    profile: str,
    label: str,
    workload: object,
    supplemental_workload: object | None,
    supplemental_reference: object | None,
    tolerance: object,
    cv_limit: object,
) -> list[dict[str, float]]:
    raw = _load_json(path, label)
    if not isinstance(raw, dict):
        raise FinalReleaseVerificationError(
            f"{label} must be an object with core and supplemental rows"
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
        raise FinalReleaseVerificationError(
            f"{label} supplemental coverage is invalid"
        ) from error
    return _row_list(raw.get("core"), label, workload)


def _reference(value: object, label: str) -> ReferenceSpec:
    raw = _mapping(value, label)
    try:
        result = ReferenceSpec(
            ttft_ms=float(raw["ttft_ms"]),
            prefill_tps=float(raw["prefill_tps"]),
            decode_tps=float(raw["decode_tps"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise FinalReleaseVerificationError(
            f"{label} contains invalid metrics"
        ) from error
    if min(result.ttft_ms, result.prefill_tps, result.decode_tps) <= 0:
        raise FinalReleaseVerificationError(
            f"{label} metrics must be positive"
        )
    return result


def _reproduced(
    rows: list[dict[str, float]],
    reference: ReferenceSpec,
    label: str,
) -> None:
    try:
        result = evaluate(rows, reference, tolerance=0.05, cv_limit=0.03)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise FinalReleaseVerificationError(
            f"{label} cannot be evaluated: {error}"
        ) from error
    if result.status != "REPRODUCED":
        raise FinalReleaseVerificationError(
            f"{label} did not reproduce: {result.status}"
        )


def _verify_signature_hardware_and_supply_chain(
    raw: dict[str, Any],
    provenance: dict[str, Any],
    root: Path,
    evidence: dict[str, dict[str, Any]],
    used: set[str],
) -> str:
    signature, signature_relative = _artifact(
        provenance.get("signature_bundle"),
        "signature bundle",
        evidence,
        used,
    )
    if provenance.get("signature_bundle_sha256") != signature["sha256"]:
        raise FinalReleaseVerificationError("signature bundle SHA256 mismatch")
    signature_path = root / signature_relative
    signature_json = _load_json(signature_path, "signature bundle")
    if not isinstance(signature_json, dict) or not signature_json:
        raise FinalReleaseVerificationError(
            "signature bundle must be a non-empty JSON object"
        )

    hardware_artifact, hardware_relative = _artifact(
        provenance.get("hardware_fingerprint"),
        "hardware fingerprint artifact",
        evidence,
        used,
    )
    fingerprint = _require_sha(
        provenance.get("hardware_fingerprint_sha256"),
        "hardware fingerprint",
    )
    if hardware_artifact.get("fingerprint_sha256") != fingerprint:
        raise FinalReleaseVerificationError(
            "hardware fingerprint metadata does not match"
        )
    hardware_document = _load_yaml(
        root / hardware_relative,
        "hardware fingerprint",
    )
    if (
        hardware_document.get("schema_version") != 1
        or hardware_document.get("fingerprint_sha256") != fingerprint
    ):
        raise FinalReleaseVerificationError(
            "hardware fingerprint document does not match"
        )
    locked_hardware = _mapping(raw.get("hardware"), "hardware")
    for key, value in locked_hardware.items():
        if hardware_document.get(key) != value:
            raise FinalReleaseVerificationError(
                f"hardware fingerprint document differs at {key}"
            )

    supply = _mapping(provenance.get("supply_chain"), "supply chain")
    if set(supply) != {"sbom", "provenance_bundle", "vulnerability_report"}:
        raise FinalReleaseVerificationError(
            "supply chain must contain SBOM, provenance, and vulnerability evidence"
        )
    expected_formats = {
        "sbom": "spdx-json",
        "provenance_bundle": "github-attestation-jsonl",
        "vulnerability_report": "grype-json",
    }
    supply_paths: dict[str, Path] = {}
    for name, expected_format in expected_formats.items():
        artifact, relative = _artifact(
            supply[name],
            f"supply chain {name}",
            evidence,
            used,
        )
        if artifact.get("format") != expected_format:
            raise FinalReleaseVerificationError(
                f"supply chain {name} has the wrong format"
            )
        supply_paths[name] = root / relative
    if supply["vulnerability_report"].get("severity_cutoff") != "high":
        raise FinalReleaseVerificationError(
            "vulnerability report must enforce the high severity cutoff"
        )

    sbom = _mapping(_load_json(supply_paths["sbom"], "SPDX SBOM"), "SPDX SBOM")
    if (
        not str(sbom.get("spdxVersion", "")).startswith("SPDX-")
        or not isinstance(sbom.get("packages"), list)
        or not sbom["packages"]
    ):
        raise FinalReleaseVerificationError("SPDX SBOM is incomplete")

    try:
        provenance_text = supply_paths["provenance_bundle"].read_text(
            encoding="utf-8"
        )
        try:
            parsed_provenance = json.loads(provenance_text)
            statements = (
                parsed_provenance
                if isinstance(parsed_provenance, list)
                else [parsed_provenance]
            )
        except json.JSONDecodeError:
            statements = [
                json.loads(line)
                for line in provenance_text.splitlines()
                if line.strip()
            ]
    except (OSError, json.JSONDecodeError) as error:
        raise FinalReleaseVerificationError(
            "build provenance bundle must be JSON or JSONL"
        ) from error
    if not statements or not all(isinstance(item, dict) and item for item in statements):
        raise FinalReleaseVerificationError(
            "build provenance bundle contains no statements"
        )

    vulnerability = _mapping(
        _load_json(supply_paths["vulnerability_report"], "Grype report"),
        "Grype report",
    )
    descriptor = _mapping(vulnerability.get("descriptor"), "Grype descriptor")
    matches = vulnerability.get("matches")
    if str(descriptor.get("name", "")).lower() != "grype" or not isinstance(
        matches, list
    ):
        raise FinalReleaseVerificationError("Grype report is malformed")
    severe: list[str] = []
    for index, value in enumerate(matches):
        match = _mapping(value, f"Grype match[{index}]")
        finding = _mapping(
            match.get("vulnerability"),
            f"Grype match[{index}].vulnerability",
        )
        if str(finding.get("severity", "")).lower() in {"high", "critical"}:
            severe.append(str(finding.get("id", index)))
    if severe:
        raise FinalReleaseVerificationError(
            "Grype report contains High/Critical findings: " + ", ".join(severe[:10])
        )
    return fingerprint


def _verify_legal_review(
    raw: dict[str, Any],
    provenance: dict[str, Any],
    root: Path,
    evidence: dict[str, dict[str, Any]],
    used: set[str],
) -> None:
    legal_value = provenance.get("legal_review")
    if legal_value is None:
        raise FinalReleaseVerificationError(
            "final release requires an approved legal review"
        )
    legal, relative = _artifact(
        legal_value,
        "legal review",
        evidence,
        used,
    )
    document = _load_yaml(root / relative, "legal review")
    models = _mapping(raw.get("models"), "models")
    draft = _mapping(models.get("draft"), "models.draft")
    sources = _mapping(draft.get("sources"), "models.draft.sources")
    expected_revisions = {
        source: _mapping(sources.get(source), f"draft source {source}").get(
            "revision"
        )
        for source in ("huggingface", "modelscope")
    }
    reviewed_at = str(document.get("reviewed_at", ""))
    try:
        date.fromisoformat(reviewed_at)
    except ValueError as error:
        raise FinalReleaseVerificationError(
            "legal review date must be an ISO date"
        ) from error
    if (
        document.get("schema_version") != 1
        or document.get("component") != "Qwen3.6-35B-A3B-DFlash"
        or document.get("source_revisions") != expected_revisions
        or document.get("decision") != "approved-upstream-download-only"
        or document.get("redistribution_allowed") is not False
        or not str(document.get("reviewer", "")).strip()
    ):
        raise FinalReleaseVerificationError(
            "legal review does not approve pinned upstream-download-only use"
        )
    for field in (
        "component",
        "source_revisions",
        "decision",
        "redistribution_allowed",
        "reviewed_at",
        "reviewer",
    ):
        if legal.get(field) != document.get(field):
            raise FinalReleaseVerificationError(
                f"legal review lock differs from its document at {field}"
            )


def _verify_models(
    raw: dict[str, Any],
    root: Path,
    evidence: dict[str, dict[str, Any]],
    used: set[str],
) -> None:
    models = _mapping(raw.get("models"), "models")
    if set(models) != {"main", "draft"}:
        raise FinalReleaseVerificationError("models must contain main and draft")
    for name in ("main", "draft"):
        model = _mapping(models[name], f"models.{name}")
        if "manifest_path" in model or isinstance(model.get("manifest_sha256"), str):
            artifact, relative = _artifact(
                {
                    "path": model.get("manifest_path"),
                    "sha256": model.get("manifest_sha256"),
                },
                f"models.{name} local manifest",
                evidence,
                used,
            )
            document = _load_yaml(root / relative, f"models.{name} local manifest")
            if (
                document.get("schema_version") != 1
                or document.get("model") != name
                or document.get("directory") != model.get("directory")
                or document.get("files") != model.get("files")
                or artifact["sha256"] != model.get("manifest_sha256")
            ):
                raise FinalReleaseVerificationError(
                    f"models.{name} local manifest differs from the lock"
                )
            continue
        paths = _mapping(model.get("manifest_paths"), f"models.{name}.manifest_paths")
        hashes = _mapping(
            model.get("manifest_sha256"),
            f"models.{name}.manifest_sha256",
        )
        sources = {"canonical", "huggingface", "modelscope"}
        if set(paths) != sources or set(hashes) != sources:
            raise FinalReleaseVerificationError(
                f"models.{name} must bind canonical and both public manifests"
            )
        documents: list[dict[str, Any]] = []
        for source in ("canonical", "huggingface", "modelscope"):
            artifact, relative = _artifact(
                {"path": paths[source], "sha256": hashes[source]},
                f"models.{name}.{source} manifest",
                evidence,
                used,
            )
            document = _load_yaml(root / relative, f"models.{name}.{source} manifest")
            if (
                document.get("schema_version") != 1
                or document.get("model") != name
                or document.get("directory") != model.get("directory")
                or document.get("files") != model.get("files")
                or artifact["sha256"] != hashes[source]
            ):
                raise FinalReleaseVerificationError(
                    f"models.{name}.{source} manifest differs from the lock"
                )
            documents.append(document)
        if any(document != documents[0] for document in documents[1:]):
            raise FinalReleaseVerificationError(
                f"models.{name} public source manifests are not equivalent"
            )


def _assert_locked_file(
    root: Path,
    path_value: object,
    digest_value: object,
    label: str,
) -> str:
    relative, path = _safe_file(root, path_value, label)
    digest = _require_sha(digest_value, f"{label}.sha256")
    if _sha256_file(path) != digest:
        raise FinalReleaseVerificationError(f"{label} hash mismatch")
    return relative


def _verify_profiles(
    raw: dict[str, Any],
    root: Path,
    evidence: dict[str, dict[str, Any]],
    used: set[str],
) -> tuple[dict[str, dict[str, Any]], str]:
    profiles = _mapping(raw.get("profiles"), "profiles")
    if set(profiles) != {"cache-on", "cache-off"}:
        raise FinalReleaseVerificationError(
            "profiles must contain cache-on and cache-off"
        )
    image_refs: set[str] = set()
    for name in ("cache-on", "cache-off"):
        profile = _mapping(profiles[name], f"profiles.{name}")
        image = _mapping(profile.get("image"), f"profiles.{name}.image")
        image_refs.add(str(image.get("ref", "")))
        if float(profile.get("tolerance", 0)) != 0.05 or float(
            profile.get("cv_limit", 0)
        ) != 0.03:
            raise FinalReleaseVerificationError(
                f"profiles.{name} must enforce ±5% and CV <=3%"
            )
        profile_path = f"profiles/{name}/profile.yaml"
        _assert_locked_file(
            root,
            profile_path,
            profile.get("profile_sha256"),
            f"profiles.{name}.profile",
        )
        profile_document = _load_yaml(root / profile_path, f"profiles.{name}.profile")
        if profile_document.get("profile") != name:
            raise FinalReleaseVerificationError(
                f"profiles.{name} profile identity mismatch"
            )
        _assert_locked_file(
            root,
            profile.get("compose_file"),
            profile.get("compose_sha256"),
            f"profiles.{name}.compose",
        )
        _, workload = _load_locked_yaml(
            root,
            profile.get("workload"),
            profile.get("workload_sha256"),
            f"profiles.{name}.workload",
        )
        raw_artifact, raw_relative = _artifact(
            {
                "path": profile.get("raw_results"),
                "sha256": profile.get("raw_results_sha256"),
            },
            f"profiles.{name} raw results",
            evidence,
            used,
        )
        reference = _reference(profile.get("reference"), f"profiles.{name}.reference")
        _reproduced(
            _rows(
                root / raw_relative,
                f"profiles.{name} raw results",
                workload,
            ),
            reference,
            f"profiles.{name} reference",
        )
        if raw_artifact["sha256"] != profile.get("raw_results_sha256"):
            raise FinalReleaseVerificationError(
                f"profiles.{name} raw result hash mismatch"
            )

        if name == "cache-on":
            _, supplemental_workload = _load_locked_yaml(
                root,
                profile.get("supplemental_workload"),
                profile.get("supplemental_workload_sha256"),
                "profiles.cache-on supplemental workload",
            )
            _, supplemental_relative = _artifact(
                {
                    "path": profile.get("supplemental_raw_results"),
                    "sha256": profile.get("supplemental_raw_results_sha256"),
                },
                "profiles.cache-on supplemental raw results",
                evidence,
                used,
            )
            supplemental_reference = _reference(
                profile.get("supplemental_result"),
                "profiles.cache-on supplemental result",
            )
            _reproduced(
                _rows(
                    root / supplemental_relative,
                    "profiles.cache-on supplemental raw results",
                    supplemental_workload,
                ),
                supplemental_reference,
                "profiles.cache-on supplemental result",
            )
        elif any(
            key.startswith("supplemental_") for key in profile
        ):
            raise FinalReleaseVerificationError(
                "cache-off cannot contain supplemental cache-hit evidence"
            )
    if len(image_refs) != 1:
        raise FinalReleaseVerificationError(
            "both profiles must bind the same immutable image"
        )
    return profiles, image_refs.pop()


def _verify_host_environment(
    host: dict[str, Any],
    hardware: dict[str, Any],
    fingerprint: str,
    label: str,
) -> None:
    try:
        total_memory_bytes = int(host["total_memory_bytes"])
        memory_mib = int(host["memory_mib"])
        memory_free_mib = int(host["memory_free_mib"])
        available_memory_bytes = int(host["available_memory_bytes"])
        temperature_c = int(host["temperature_c"])
        free_bytes = int(host["free_bytes"])
    except (KeyError, TypeError, ValueError) as error:
        raise FinalReleaseVerificationError(f"{label} is incomplete") from error
    actual = {
        "accelerator": str(host.get("accelerator", "")),
        "architecture": str(host.get("architecture", "")).lower(),
        "cuda_version": str(host.get("cuda_version", "")),
        "driver": str(host.get("driver", "")),
        "firmware_version": str(host.get("firmware_version", "")),
        "kernel": str(host.get("kernel", "")),
        "memory_mib": memory_mib,
        "os": str(host.get("os", "")).lower(),
    }
    computed_fingerprint = sha256(
        json.dumps(
            actual,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    accepted_architectures = {str(hardware.get("architecture", "")).lower()}
    if "arm64" in accepted_architectures:
        accepted_architectures.add("aarch64")
    docker_architecture = str(host.get("docker_architecture", "")).lower()
    try:
        matches_hardware = (
            actual["os"] == str(hardware["os"]).lower()
            and actual["architecture"] in accepted_architectures
            and docker_architecture in accepted_architectures
            and re.fullmatch(
                str(hardware["accelerator_pattern"]),
                actual["accelerator"],
            )
            is not None
            and re.fullmatch(
                str(hardware["driver_pattern"]),
                actual["driver"],
            )
            is not None
            and re.fullmatch(
                str(hardware["kernel_pattern"]),
                actual["kernel"],
            )
            is not None
            and re.fullmatch(
                str(hardware["cuda_version_pattern"]),
                actual["cuda_version"],
            )
            is not None
            and re.fullmatch(
                str(hardware["firmware_pattern"]),
                actual["firmware_version"],
            )
            is not None
            and free_bytes >= int(hardware["minimum_free_bytes"])
            and memory_mib == total_memory_bytes // (1024 * 1024)
            and memory_mib >= int(hardware["minimum_memory_mib"])
            and available_memory_bytes <= total_memory_bytes
            and memory_free_mib
            == available_memory_bytes // (1024 * 1024)
            and available_memory_bytes
            >= int(hardware["minimum_available_memory_bytes"])
            and temperature_c <= int(hardware["maximum_temperature_c"])
            and hardware["require_nvidia_container_runtime"] is True
        )
    except (KeyError, TypeError, ValueError, re.error) as error:
        raise FinalReleaseVerificationError(
            f"{label} cannot be checked against locked hardware"
        ) from error
    if (
        host.get("strict_ok") is not True
        or host.get("issues") != []
        or not matches_hardware
        or temperature_c < 0
        or host.get("nvidia_container_runtime") is not True
        or host.get("thermal_slowdown_active") is not False
        or host.get("power_supply_attested") is not True
        or host.get("hardware_fingerprint_sha256") != fingerprint
        or computed_fingerprint != fingerprint
    ):
        raise FinalReleaseVerificationError(
            f"{label} does not match the locked GB10 hardware"
        )


def _verify_certification(
    provenance: dict[str, Any],
    profiles: dict[str, dict[str, Any]],
    image_ref: str,
    fingerprint: str,
    hardware: dict[str, Any],
    release: str,
    root: Path,
    evidence: dict[str, dict[str, Any]],
    used: set[str],
) -> None:
    values = provenance.get("certification")
    if not isinstance(values, list) or len(values) < 2:
        raise FinalReleaseVerificationError(
            "final release certification requires two machines"
        )
    machine_ids: set[str] = set()
    device_identities: set[str] = set()
    machine_fingerprints: set[str] = set()
    raw_hashes: set[str] = set()
    for index, value in enumerate(values):
        machine = _mapping(value, f"certification[{index}]")
        machine_id = str(machine.get("machine_id", ""))
        if not MACHINE_RE.fullmatch(machine_id) or machine_id in machine_ids:
            raise FinalReleaseVerificationError(
                "certification machine IDs must be valid and distinct"
            )
        machine_ids.add(machine_id)
        machine_fingerprint = _require_sha(
            machine.get("hardware_fingerprint_sha256"),
            f"certification {machine_id} hardware fingerprint",
        )
        device_identity = _require_sha(
            machine.get("device_identity_commitment_sha256"),
            f"certification {machine_id} device identity commitment",
        )
        if device_identity in device_identities:
            raise FinalReleaseVerificationError(
                "certification requires distinct device identities"
            )
        if machine.get("independent_physical_machine_attested") is not True:
            raise FinalReleaseVerificationError(
                "certification requires a physical machine attestation"
            )
        device_identities.add(device_identity)
        machine_fingerprints.add(machine_fingerprint)
        _, machine_relative = _artifact(
            machine,
            f"certification[{index}] document",
            evidence,
            used,
        )
        machine_profiles = _mapping(
            machine.get("profiles"),
            f"certification[{index}].profiles",
        )
        if set(machine_profiles) != {"cache-on", "cache-off"}:
            raise FinalReleaseVerificationError(
                f"certification {machine_id} must contain both profiles"
            )
        document = _mapping(
            _load_json(root / machine_relative, f"certification {machine_id}"),
            f"certification {machine_id}",
        )
        expected_document = {
            "schema_version": 1,
            "machine_id": machine_id,
            "release": release,
            "image_ref": image_ref,
            "hardware_fingerprint_sha256": machine_fingerprint,
            "device_identity_commitment_sha256": device_identity,
            "independent_physical_machine_attested": True,
            "profiles": machine_profiles,
        }
        if document != expected_document:
            raise FinalReleaseVerificationError(
                f"certification {machine_id} document is not canonical"
            )
        for name in ("cache-on", "cache-off"):
            result = _mapping(
                machine_profiles[name],
                f"certification {machine_id} {name}",
            )
            locked_profile = profiles[name]
            if result.get("status") != "REPRODUCED":
                raise FinalReleaseVerificationError(
                    f"certification {machine_id} {name} is not REPRODUCED"
                )
            for field in ("profile_sha256", "compose_sha256", "workload_sha256"):
                if result.get(field) != locked_profile.get(field):
                    raise FinalReleaseVerificationError(
                        f"certification {machine_id} {name} {field} mismatch"
                    )
            raw_artifact, raw_relative = _artifact(
                {
                    "path": result.get("raw_results"),
                    "sha256": result.get("raw_results_sha256"),
                },
                f"certification {machine_id} {name} raw results",
                evidence,
                used,
            )
            if raw_artifact["sha256"] in raw_hashes:
                raise FinalReleaseVerificationError(
                    "certification machines must provide independent raw results"
                )
            raw_hashes.add(raw_artifact["sha256"])
            reference = _reference(
                locked_profile.get("reference"),
                f"profiles.{name}.reference",
            )
            _, workload = _load_locked_yaml(
                root,
                locked_profile.get("workload"),
                locked_profile.get("workload_sha256"),
                f"certification {machine_id} {name} workload",
            )
            supplemental_workload: object | None = None
            if name == "cache-on":
                _, supplemental_workload = _load_locked_yaml(
                    root,
                    locked_profile.get("supplemental_workload"),
                    locked_profile.get("supplemental_workload_sha256"),
                    f"certification {machine_id} cache-on supplemental workload",
                )
            _reproduced(
                _certification_rows(
                    root / raw_relative,
                    name,
                    f"certification {machine_id} {name} raw results",
                    workload,
                    supplemental_workload,
                    locked_profile.get("supplemental_result"),
                    locked_profile.get("tolerance"),
                    locked_profile.get("cv_limit"),
                ),
                reference,
                f"certification {machine_id} {name}",
            )
            _, environment_relative = _artifact(
                {
                    "path": result.get("environment"),
                    "sha256": result.get("environment_sha256"),
                },
                f"certification {machine_id} {name} environment",
                evidence,
                used,
            )
            environment = _mapping(
                _load_json(
                    root / environment_relative,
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
                raise FinalReleaseVerificationError(
                    f"certification {machine_id} {name} environment is not strict"
                )
            _verify_host_environment(
                host,
                hardware,
                machine_fingerprint,
                f"certification {machine_id} {name} host environment",
            )
            if (
                host.get("device_identity_commitment_sha256")
                != device_identity
            ):
                raise FinalReleaseVerificationError(
                    f"certification {machine_id} {name} device identity mismatch"
                )
    if fingerprint not in machine_fingerprints:
        raise FinalReleaseVerificationError(
            "certification must include the reference hardware fingerprint"
        )


def verify_final_release(lock_path: Path, repository_root: Path) -> None:
    try:
        root = repository_root.resolve(strict=True)
    except FileNotFoundError as error:
        raise FinalReleaseVerificationError(
            "repository root does not exist"
        ) from error
    lock_value: object = lock_path
    if lock_path.is_absolute():
        try:
            lock_value = lock_path.relative_to(root).as_posix()
        except ValueError as error:
            raise FinalReleaseVerificationError(
                "release lock must be inside the repository"
            ) from error
    relative_lock, resolved_lock = _safe_file(root, lock_value, "release lock")
    raw = _load_yaml(resolved_lock, "release lock")
    release = str(raw.get("release", ""))
    if not RELEASE_RE.fullmatch(release):
        raise FinalReleaseVerificationError("release version is invalid")
    expected_lock = f"releases/{release}/release-lock.yaml"
    if relative_lock != expected_lock:
        raise FinalReleaseVerificationError(
            f"final release lock must be {expected_lock}"
        )
    if raw.get("schema_version") != 1 or raw.get("release_state") != "final":
        raise FinalReleaseVerificationError(
            "release lock must be schema version one in final state"
        )
    try:
        parsed_lock = load_lock(resolved_lock)
        verify_release_files(parsed_lock, root)
    except (LockValidationError, RuntimeError, KeyError, TypeError, ValueError) as error:
        raise FinalReleaseVerificationError(
            f"release lock core validation failed: {error}"
        ) from error
    if parsed_lock.release != release:
        raise FinalReleaseVerificationError("release identity mismatch")

    provenance = _mapping(raw.get("provenance"), "provenance")
    if not BASE_IMAGE_RE.fullmatch(str(provenance.get("base_image", ""))):
        raise FinalReleaseVerificationError("base image must use an immutable digest")
    if not COMMIT_RE.fullmatch(str(provenance.get("sglang_commit", ""))):
        raise FinalReleaseVerificationError("SGLang commit is invalid")
    source_manifest = _assert_locked_file(
        root,
        "container/source-manifest.txt",
        provenance.get("container_source_manifest_sha256"),
        "container source manifest",
    )
    if source_manifest != "container/source-manifest.txt":
        raise FinalReleaseVerificationError("container source manifest path mismatch")

    required_licenses = {
        "LICENSE",
        "NOTICE",
        "docs/licenses.md",
        "docs/en/licenses.md",
        "docs/zh-CN/licenses.md",
    }
    licenses = provenance.get("licenses")
    if not isinstance(licenses, list) or not required_licenses.issubset(
        {str(value) for value in licenses}
    ):
        raise FinalReleaseVerificationError(
            "release licenses must include LICENSE, NOTICE, the license gateway, "
            "and both language inventories"
        )
    for index, value in enumerate(licenses):
        _, license_path = _safe_file(root, value, f"license[{index}]")
        if not license_path.read_text(encoding="utf-8").strip():
            raise FinalReleaseVerificationError(
                f"license[{index}] must not be empty"
            )

    evidence = _evidence(provenance, root, release)
    used: set[str] = set()
    fingerprint = _verify_signature_hardware_and_supply_chain(
        raw,
        provenance,
        root,
        evidence,
        used,
    )
    _verify_legal_review(raw, provenance, root, evidence, used)
    _verify_models(raw, root, evidence, used)
    profiles, image_ref = _verify_profiles(raw, root, evidence, used)
    _verify_certification(
        provenance,
        profiles,
        image_ref,
        fingerprint,
        _mapping(raw.get("hardware"), "hardware"),
        release,
        root,
        evidence,
        used,
    )
    unused = sorted(set(evidence).difference(used))
    if unused:
        raise FinalReleaseVerificationError(
            "release evidence contains unreferenced files: " + ", ".join(unused[:5])
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=Path("."))
    args = parser.parse_args()
    try:
        verify_final_release(args.lock, args.repository_root)
    except FinalReleaseVerificationError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
