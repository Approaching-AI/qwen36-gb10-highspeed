from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
import math
import re
from typing import Any

from .lockfile import ReferenceSpec
from .metrics import evaluate


class CertificationValidationError(ValueError):
    pass


def validate_workload_coverage(
    workload: object,
    rows: Sequence[object],
) -> None:
    """Require one measured row for every locked workload request and round."""
    if not isinstance(workload, Mapping):
        raise CertificationValidationError(
            "locked workload must be a mapping"
        )
    requests = workload.get("requests")
    if (
        not isinstance(requests, list)
        or not requests
        or not all(isinstance(request, Mapping) for request in requests)
    ):
        raise CertificationValidationError(
            "locked workload requests must be a non-empty list of mappings"
        )

    expected = {
        (round_number, request_number)
        for round_number in (1, 2, 3)
        for request_number in range(len(requests))
    }
    observed: set[tuple[int, int]] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise CertificationValidationError(
                "raw results workload coverage requires mapping rows"
            )
        round_number = row.get("round")
        request_number = row.get("request")
        if type(round_number) is not int or type(request_number) is not int:
            raise CertificationValidationError(
                "raw results workload coverage requires integer round and request IDs"
            )
        if round_number not in (1, 2, 3):
            raise CertificationValidationError(
                "raw results workload coverage must contain exactly rounds 1, 2, and 3"
            )
        pair = (round_number, request_number)
        if pair not in expected:
            raise CertificationValidationError(
                "raw results workload coverage contains an extra request"
            )
        if pair in observed:
            raise CertificationValidationError(
                "raw results workload coverage contains a duplicate request"
            )
        observed.add(pair)
    if observed != expected:
        raise CertificationValidationError(
            "raw results workload coverage is missing a measured request"
        )


def validate_certification_supplemental(
    profile: str,
    raw_results: Mapping[str, object],
    supplemental_workload: object | None,
    supplemental_reference: object | None,
    tolerance: object,
    cv_limit: object,
) -> list[dict[str, float]]:
    """Bind formal cache-on supplemental rows to its locked workload."""
    supplemental = raw_results.get("supplemental")
    if profile == "cache-on":
        if not isinstance(supplemental, list):
            raise CertificationValidationError(
                "cache-on certification supplemental must be a row list"
            )
        if supplemental_workload is None:
            raise CertificationValidationError(
                "cache-on certification supplemental workload is missing"
            )
        validate_workload_coverage(supplemental_workload, supplemental)
        if not isinstance(supplemental_reference, Mapping):
            raise CertificationValidationError(
                "cache-on certification supplemental reference is missing"
            )
        try:
            reference = ReferenceSpec(
                ttft_ms=float(supplemental_reference["ttft_ms"]),
                prefill_tps=float(supplemental_reference["prefill_tps"]),
                decode_tps=float(supplemental_reference["decode_tps"]),
            )
            normalized = [
                {
                    "round": int(row["round"]),
                    "request": int(row["request"]),
                    "ttft_ms": float(row["ttft_ms"]),
                    "prefill_tps": float(row["prefill_tps"]),
                    "decode_tps": float(row["decode_tps"]),
                }
                for row in supplemental
            ]
            tolerance_value = float(tolerance)
            cv_limit_value = float(cv_limit)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise CertificationValidationError(
                "cache-on certification supplemental metrics are invalid"
            ) from error
        values = (
            reference.ttft_ms,
            reference.prefill_tps,
            reference.decode_tps,
            tolerance_value,
            cv_limit_value,
            *(
                value
                for row in normalized
                for value in (
                    row["ttft_ms"],
                    row["prefill_tps"],
                    row["decode_tps"],
                )
            ),
        )
        if (
            not all(math.isfinite(value) for value in values)
            or min(
                reference.ttft_ms,
                reference.prefill_tps,
                reference.decode_tps,
                tolerance_value,
                cv_limit_value,
            )
            <= 0
            or any(
                value < 0
                for row in normalized
                for value in (
                    row["ttft_ms"],
                    row["prefill_tps"],
                    row["decode_tps"],
                )
            )
        ):
            raise CertificationValidationError(
                "cache-on certification supplemental metrics are invalid"
            )
        try:
            evaluation = evaluate(
                normalized,
                reference,
                tolerance=tolerance_value,
                cv_limit=cv_limit_value,
            )
        except (
            KeyError,
            TypeError,
            ValueError,
            ZeroDivisionError,
            OverflowError,
        ) as error:
            raise CertificationValidationError(
                "cache-on certification supplemental metrics are invalid"
            ) from error
        if evaluation.status != "REPRODUCED":
            raise CertificationValidationError(
                "cache-on certification supplemental did not reproduce"
            )
        return normalized
    if profile == "cache-off":
        if supplemental is not None:
            raise CertificationValidationError(
                "cache-off certification supplemental must be null or absent"
            )
        return []
    raise CertificationValidationError(
        "certification profile must be cache-on or cache-off"
    )


def validate_certification_host(
    host: Mapping[str, Any],
    hardware: Mapping[str, Any],
    fingerprint: str,
    device_identity_commitment: str,
) -> None:
    try:
        total_memory_bytes = int(host["total_memory_bytes"])
        memory_mib = int(host["memory_mib"])
        memory_free_mib = int(host["memory_free_mib"])
        available_memory_bytes = int(host["available_memory_bytes"])
        temperature_c = int(host["temperature_c"])
        free_bytes = int(host["free_bytes"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise CertificationValidationError(
            "host evidence is incomplete"
        ) from error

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
    accepted_architectures = {str(hardware["architecture"]).lower()}
    if "arm64" in accepted_architectures:
        accepted_architectures.add("aarch64")
    docker_architecture = str(host.get("docker_architecture", "")).lower()

    if (
        host.get("strict_ok") is not True
        or host.get("issues") != []
        or actual["os"] != str(hardware["os"]).lower()
        or actual["architecture"] not in accepted_architectures
        or docker_architecture not in accepted_architectures
        or re.fullmatch(
            str(hardware["accelerator_pattern"]),
            actual["accelerator"],
        )
        is None
        or not re.fullmatch(
            str(hardware["driver_pattern"]),
            actual["driver"],
        )
        or not re.fullmatch(
            str(hardware["kernel_pattern"]),
            actual["kernel"],
        )
        or not re.fullmatch(
            str(hardware["cuda_version_pattern"]),
            actual["cuda_version"],
        )
        or not re.fullmatch(
            str(hardware["firmware_pattern"]),
            actual["firmware_version"],
        )
        or memory_mib != total_memory_bytes // (1024 * 1024)
        or memory_mib < int(hardware["minimum_memory_mib"])
        or available_memory_bytes > total_memory_bytes
        or memory_free_mib != available_memory_bytes // (1024 * 1024)
        or available_memory_bytes
        < int(hardware["minimum_available_memory_bytes"])
        or temperature_c < 0
        or temperature_c > int(hardware["maximum_temperature_c"])
        or host.get("nvidia_container_runtime") is not True
        or host.get("thermal_slowdown_active") is not False
        or host.get("power_supply_attested") is not True
        or free_bytes < int(hardware["minimum_free_bytes"])
        or host.get("hardware_fingerprint_sha256") != fingerprint
        or computed_fingerprint != fingerprint
        or host.get("device_identity_commitment_sha256")
        != device_identity_commitment
    ):
        raise CertificationValidationError(
            "host evidence does not match the locked GB10 hardware"
        )
