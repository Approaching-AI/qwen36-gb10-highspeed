from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

from .lockfile import HardwareSpec


Runner = Callable[[list[str]], str]


@dataclass(frozen=True)
class HostReport:
    strict_ok: bool
    os: str
    architecture: str
    kernel: str
    docker_architecture: str
    accelerator: str
    driver: str
    total_memory_bytes: int
    memory_mib: int
    memory_free_mib: int
    available_memory_bytes: int
    temperature_c: int
    cuda_version: str
    firmware_version: str
    nvidia_container_runtime: bool
    thermal_slowdown_active: bool
    power_supply_attested: bool
    free_bytes: int
    hardware_fingerprint_sha256: str
    device_identity_commitment_sha256: str
    issues: tuple[str, ...]

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _run(command: list[str]) -> str:
    return subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=True,
    ).stdout


def _read_memory_bytes() -> tuple[int, int]:
    total = 0
    available = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        pass
    return total, available


def _read_device_identity() -> str:
    for path in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
        try:
            value = path.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if value:
            return value
    return ""


def _device_identity_commitment(machine_id: str, salt: str) -> str:
    if (
        not re.fullmatch(r"[0-9a-f]{32}", machine_id)
        or machine_id == "0" * 32
        or not re.fullmatch(r"[0-9a-f]{64}", salt)
    ):
        return ""
    return hmac.new(
        bytes.fromhex(machine_id),
        b"qwen36-gb10-repro-device-v1\0" + bytes.fromhex(salt),
        sha256,
    ).hexdigest()


def _thermal_reason_active(value: str) -> bool:
    normalized = value.strip().lower()
    return normalized not in {
        "0",
        "0x0000000000000000",
        "false",
        "inactive",
        "no",
        "not active",
    }


def probe_host(
    spec: HardwareSpec,
    data_root: Path,
    *,
    runner: Runner = _run,
    system: str | None = None,
    machine: str | None = None,
    kernel: str | None = None,
    total_memory_bytes: int | None = None,
    available_memory_bytes: int | None = None,
    power_supply_attested: bool | None = None,
    device_identity: str | None = None,
) -> HostReport:
    actual_os = (system or platform.system()).lower()
    actual_machine = (machine or platform.machine()).lower()
    actual_kernel = kernel or platform.release()
    issues: list[str] = []

    if actual_os != spec.os:
        issues.append(f"operating system mismatch: {actual_os}")
    accepted_architectures = {spec.architecture}
    if spec.architecture == "arm64":
        accepted_architectures.add("aarch64")
    if actual_machine not in accepted_architectures:
        issues.append(f"architecture mismatch: {actual_machine}")

    docker_arch = runner(
        ["docker", "info", "--format", "{{.Architecture}}"]
    ).strip()
    if docker_arch not in {"arm64", "aarch64"}:
        issues.append(f"Docker architecture mismatch: {docker_arch}")

    gpu_line = runner(
        [
            "nvidia-smi",
            (
                "--query-gpu=name,driver_version,temperature.gpu,vbios_version,"
                "clocks_throttle_reasons.hw_thermal_slowdown,"
                "clocks_throttle_reasons.sw_thermal_slowdown"
            ),
            "--format=csv,noheader,nounits",
        ]
    ).splitlines()[0]
    (
        accelerator,
        driver,
        temperature,
        firmware_version,
        hardware_thermal_reason,
        software_thermal_reason,
    ) = [
        item.strip() for item in gpu_line.split(",")
    ]
    if not re.fullmatch(spec.accelerator_pattern, accelerator):
        issues.append(f"accelerator mismatch: {accelerator}")
    if not re.fullmatch(spec.driver_pattern, driver):
        issues.append(f"driver mismatch: {driver}")
    if not re.fullmatch(spec.kernel_pattern, actual_kernel):
        issues.append(f"kernel mismatch: {actual_kernel}")
    if not re.fullmatch(spec.firmware_pattern, firmware_version):
        issues.append(f"firmware mismatch: {firmware_version}")

    temperature_c = int(temperature)
    if temperature_c > spec.maximum_temperature_c:
        issues.append(f"GPU temperature is too high: {temperature_c} C")
    thermal_slowdown_active = any(
        _thermal_reason_active(value)
        for value in (hardware_thermal_reason, software_thermal_reason)
    )
    if thermal_slowdown_active:
        issues.append("thermal slowdown is active")

    container_info = runner(["nvidia-container-cli", "info"])
    cuda_match = re.search(
        r"(?im)^\s*CUDA version\s*:\s*([^\s]+)\s*$",
        container_info,
    )
    cuda_version = cuda_match.group(1) if cuda_match else ""
    nvidia_container_runtime = bool(
        cuda_match and re.search(r"(?im)^\s*Device Index\s*:", container_info)
    )
    if spec.require_nvidia_container_runtime and not nvidia_container_runtime:
        issues.append("NVIDIA container runtime cannot enumerate the GB10 device")
    if not cuda_version or not re.fullmatch(
        spec.cuda_version_pattern,
        cuda_version,
    ):
        issues.append(f"CUDA compatibility mismatch: {cuda_version or 'unknown'}")

    active = runner(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader",
        ]
    ).strip()
    if active:
        issues.append(f"active GPU process detected: {active}")

    data_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(data_root).free
    if free_bytes < spec.minimum_free_bytes:
        issues.append(f"insufficient disk: {free_bytes} bytes free")

    detected_total_memory_bytes, detected_available_memory_bytes = (
        _read_memory_bytes()
    )
    actual_total_memory_bytes = (
        total_memory_bytes
        if total_memory_bytes is not None
        else detected_total_memory_bytes
    )
    actual_available_memory_bytes = (
        available_memory_bytes
        if available_memory_bytes is not None
        else detected_available_memory_bytes
    )
    memory_mib = actual_total_memory_bytes // (1024 * 1024)
    memory_free_mib = actual_available_memory_bytes // (1024 * 1024)
    if memory_mib < spec.minimum_memory_mib:
        issues.append(f"insufficient unified system memory: {memory_mib} MiB")
    if actual_available_memory_bytes < spec.minimum_available_memory_bytes:
        issues.append(
            "insufficient available system memory: "
            f"{actual_available_memory_bytes} bytes"
        )

    actual_power_supply_attested = (
        power_supply_attested
        if power_supply_attested is not None
        else os.environ.get("QWEN36_POWER_SUPPLY_ATTESTED") == "1"
    )
    if not actual_power_supply_attested:
        issues.append(
            "required power supply was not attested: "
            + spec.power_supply_requirement
        )

    machine_id = (
        device_identity.strip().lower()
        if device_identity is not None
        else _read_device_identity()
    )
    device_identity_commitment_sha256 = _device_identity_commitment(
        machine_id,
        spec.device_identity_salt,
    )
    if not device_identity_commitment_sha256:
        issues.append("device identity is missing or invalid")

    hardware_fingerprint_sha256 = sha256(
        json.dumps(
            {
                "accelerator": accelerator,
                "architecture": actual_machine,
                "cuda_version": cuda_version,
                "driver": driver,
                "firmware_version": firmware_version,
                "kernel": actual_kernel,
                "memory_mib": memory_mib,
                "os": actual_os,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()

    return HostReport(
        strict_ok=not issues,
        os=actual_os,
        architecture=actual_machine,
        kernel=actual_kernel,
        docker_architecture=docker_arch,
        accelerator=accelerator,
        driver=driver,
        total_memory_bytes=actual_total_memory_bytes,
        memory_mib=memory_mib,
        memory_free_mib=memory_free_mib,
        available_memory_bytes=actual_available_memory_bytes,
        temperature_c=temperature_c,
        cuda_version=cuda_version,
        firmware_version=firmware_version,
        nvidia_container_runtime=nvidia_container_runtime,
        thermal_slowdown_active=thermal_slowdown_active,
        power_supply_attested=actual_power_supply_attested,
        free_bytes=free_bytes,
        hardware_fingerprint_sha256=hardware_fingerprint_sha256,
        device_identity_commitment_sha256=(
            device_identity_commitment_sha256
        ),
        issues=tuple(issues),
    )
