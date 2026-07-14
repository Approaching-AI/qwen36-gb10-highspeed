#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import fields
import os
from pathlib import Path
import re
import secrets
from typing import Any

import yaml

from qwen36_repro.host import HostReport, probe_host
from qwen36_repro.lockfile import (
    GB10_ACCELERATOR_PATTERN,
    HardwareSpec,
    SHA_RE,
    STRICT_MAXIMUM_TEMPERATURE_C,
    STRICT_MINIMUM_AVAILABLE_MEMORY_BYTES,
    STRICT_MINIMUM_FREE_BYTES,
    STRICT_MINIMUM_MEMORY_MIB,
    STRICT_POWER_SUPPLY_REQUIREMENT,
    validate_strict_hardware_spec,
)


ACCELERATOR_PATTERN = GB10_ACCELERATOR_PATTERN
MINIMUM_FREE_BYTES = STRICT_MINIMUM_FREE_BYTES
MINIMUM_MEMORY_MIB = STRICT_MINIMUM_MEMORY_MIB
MINIMUM_AVAILABLE_MEMORY_BYTES = STRICT_MINIMUM_AVAILABLE_MEMORY_BYTES
MAXIMUM_TEMPERATURE_C = STRICT_MAXIMUM_TEMPERATURE_C
POWER_SUPPLY_REQUIREMENT = STRICT_POWER_SUPPLY_REQUIREMENT


def provisional_hardware_spec(device_identity_salt: str) -> HardwareSpec:
    return HardwareSpec(
        os="linux",
        architecture="arm64",
        accelerator_pattern=ACCELERATOR_PATTERN,
        driver_pattern=r"580\..+",
        kernel_pattern=r".+",
        minimum_free_bytes=MINIMUM_FREE_BYTES,
        cuda_version_pattern=r"13\.0",
        firmware_pattern=r".+",
        minimum_memory_mib=MINIMUM_MEMORY_MIB,
        minimum_available_memory_bytes=MINIMUM_AVAILABLE_MEMORY_BYTES,
        maximum_temperature_c=MAXIMUM_TEMPERATURE_C,
        require_nvidia_container_runtime=True,
        power_supply_requirement=POWER_SUPPLY_REQUIREMENT,
        device_identity_salt=device_identity_salt,
    )


def hardware_document(
    report: HostReport,
    device_identity_salt: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "os": "linux",
        "architecture": "arm64",
        "accelerator_pattern": ACCELERATOR_PATTERN,
        "driver_pattern": re.escape(report.driver),
        "kernel_pattern": re.escape(report.kernel),
        "minimum_free_bytes": MINIMUM_FREE_BYTES,
        "cuda_version_pattern": re.escape(report.cuda_version),
        "firmware_pattern": re.escape(report.firmware_version),
        "minimum_memory_mib": MINIMUM_MEMORY_MIB,
        "minimum_available_memory_bytes": MINIMUM_AVAILABLE_MEMORY_BYTES,
        "maximum_temperature_c": MAXIMUM_TEMPERATURE_C,
        "require_nvidia_container_runtime": True,
        "power_supply_requirement": POWER_SUPPLY_REQUIREMENT,
        "device_identity_salt": device_identity_salt,
        "fingerprint_sha256": report.hardware_fingerprint_sha256,
    }


def hardware_spec(document: dict[str, Any]) -> HardwareSpec:
    try:
        values = {
            field.name: document[field.name]
            for field in fields(HardwareSpec)
        }
        for name in (
            "minimum_free_bytes",
            "minimum_memory_mib",
            "minimum_available_memory_bytes",
            "maximum_temperature_c",
        ):
            values[name] = int(values[name])
        spec = HardwareSpec(**values)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("candidate hardware document is incomplete") from error
    if not SHA_RE.fullmatch(spec.device_identity_salt):
        raise ValueError("candidate device identity salt is invalid")
    validate_strict_hardware_spec(spec)
    return spec


def _power_supply_attested() -> bool:
    return (
        os.environ.get("POWER_SUPPLY_ATTESTED") == "true"
        or os.environ.get("QWEN36_POWER_SUPPLY_ATTESTED") == "1"
    )


def _strict_report(spec: HardwareSpec, data_root: Path) -> HostReport:
    report = probe_host(
        spec,
        data_root,
        power_supply_attested=_power_supply_attested(),
    )
    if not report.strict_ok:
        raise RuntimeError(
            "strict candidate host check failed: " + "; ".join(report.issues)
        )
    return report


def initialize(hardware_path: Path, output_path: Path, data_root: Path) -> None:
    salt = secrets.token_hex(32)
    report = _strict_report(provisional_hardware_spec(salt), data_root)
    document = hardware_document(report, salt)
    hardware_path.parent.mkdir(parents=True, exist_ok=True)
    hardware_path.write_text(
        yaml.safe_dump(document, sort_keys=False),
        encoding="utf-8",
    )
    report.write(output_path)


def capture(hardware_path: Path, output_path: Path, data_root: Path) -> None:
    document = yaml.safe_load(hardware_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("candidate hardware document must be a mapping")
    _strict_report(hardware_spec(document), data_root).write(output_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("initialize", "capture"))
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "initialize":
        initialize(args.hardware, args.output, args.data_root)
    else:
        capture(args.hardware, args.output, args.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
