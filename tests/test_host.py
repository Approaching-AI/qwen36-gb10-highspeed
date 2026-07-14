from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pytest

from qwen36_repro.host import probe_host
from qwen36_repro.lockfile import HardwareSpec


GPU_QUERY = (
    "--query-gpu=name,driver_version,temperature.gpu,vbios_version,"
    "clocks_throttle_reasons.hw_thermal_slowdown,"
    "clocks_throttle_reasons.sw_thermal_slowdown"
)


def _spec() -> HardwareSpec:
    return HardwareSpec(
        os="linux",
        architecture="arm64",
        accelerator_pattern=r"(?:NVIDIA GB10|DGX Spark)",
        driver_pattern=r"580\.126\.09",
        kernel_pattern=r"6\.8\.0",
        minimum_free_bytes=1,
        cuda_version_pattern=r"13\.0",
        firmware_pattern=r"9A\.0B\.0F\.00\.1D",
        minimum_memory_mib=120000,
        minimum_available_memory_bytes=80_000_000_000,
        maximum_temperature_c=80,
        require_nvidia_container_runtime=True,
        power_supply_requirement="NVIDIA supplied 240W adapter",
        device_identity_salt="c" * 64,
    )


def _outputs() -> dict[tuple[str, ...], str]:
    return {
        ("docker", "info", "--format", "{{.Architecture}}"): "aarch64\n",
        (
            "nvidia-smi",
            GPU_QUERY,
            "--format=csv,noheader,nounits",
        ): (
            "NVIDIA GB10, 580.126.09, 42, "
            "9A.0B.0F.00.1D, Not Active, Not Active\n"
        ),
        (
            "nvidia-smi",
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader",
        ): "",
        ("nvidia-container-cli", "info"): (
            "NVRM version: 580.126.09\nCUDA version: 13.0\nDevice Index: 0\n"
        ),
    }


def _probe(
    tmp_path: Path,
    outputs: dict[tuple[str, ...], str],
    *,
    total_memory_bytes: int = 125_509_728 * 1024,
    available_memory_bytes: int = 120_324_632 * 1024,
    power_supply_attested: bool = True,
):
    return probe_host(
        _spec(),
        tmp_path,
        runner=lambda command: outputs[tuple(command)],
        system="Linux",
        machine="aarch64",
        kernel="6.8.0",
        total_memory_bytes=total_memory_bytes,
        available_memory_bytes=available_memory_bytes,
        power_supply_attested=power_supply_attested,
        device_identity="0123456789abcdef0123456789abcdef",
    )


def test_probe_host_accepts_idle_arm64_gb10(tmp_path: Path) -> None:
    report = _probe(tmp_path, _outputs())

    assert report.strict_ok
    assert report.issues == ()
    assert report.cuda_version == "13.0"
    assert report.firmware_version == "9A.0B.0F.00.1D"
    assert report.nvidia_container_runtime is True
    assert report.thermal_slowdown_active is False
    assert report.total_memory_bytes == 125_509_728 * 1024
    expected_fingerprint = sha256(
        json.dumps(
            {
                "accelerator": "NVIDIA GB10",
                "architecture": "aarch64",
                "cuda_version": "13.0",
                "driver": "580.126.09",
                "firmware_version": "9A.0B.0F.00.1D",
                "kernel": "6.8.0",
                "memory_mib": 122568,
                "os": "linux",
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    assert report.hardware_fingerprint_sha256 == expected_fingerprint
    assert len(report.device_identity_commitment_sha256) == 64


def test_device_identity_commitment_is_salted_and_never_exposes_machine_id(
    tmp_path: Path,
) -> None:
    first = _probe(tmp_path, _outputs())
    changed_spec = HardwareSpec(
        **{
            **_spec().__dict__,
            "device_identity_salt": "d" * 64,
        }
    )
    second = probe_host(
        changed_spec,
        tmp_path,
        runner=lambda command: _outputs()[tuple(command)],
        system="Linux",
        machine="aarch64",
        kernel="6.8.0",
        total_memory_bytes=125_509_728 * 1024,
        available_memory_bytes=120_324_632 * 1024,
        power_supply_attested=True,
        device_identity="0123456789abcdef0123456789abcdef",
    )

    assert first.device_identity_commitment_sha256 != (
        second.device_identity_commitment_sha256
    )
    assert "0123456789abcdef" not in json.dumps(first.__dict__)


def test_probe_host_rejects_missing_device_identity(tmp_path: Path) -> None:
    report = probe_host(
        _spec(),
        tmp_path,
        runner=lambda command: _outputs()[tuple(command)],
        system="Linux",
        machine="aarch64",
        kernel="6.8.0",
        total_memory_bytes=125_509_728 * 1024,
        available_memory_bytes=120_324_632 * 1024,
        power_supply_attested=True,
        device_identity="not-a-machine-id",
    )

    assert not report.strict_ok
    assert any("device identity" in issue for issue in report.issues)


@pytest.mark.parametrize(
    ("gpu_line", "expected_issue"),
    [
        (
            "NVIDIA GB100, 580.126.09, 42, "
            "9A.0B.0F.00.1D, Not Active, Not Active\n",
            "accelerator",
        ),
        (
            "NVIDIA GB10, 580.126.09, 90, "
            "9A.0B.0F.00.1D, Not Active, Not Active\n",
            "temperature",
        ),
        (
            "NVIDIA GB10, 580.126.09, 42, "
            "unexpected, Not Active, Not Active\n",
            "firmware",
        ),
        (
            "NVIDIA GB10, 580.126.09, 42, "
            "9A.0B.0F.00.1D, Active, Not Active\n",
            "thermal slowdown",
        ),
    ],
)
def test_probe_host_rejects_invalid_gpu_state(
    tmp_path: Path,
    gpu_line: str,
    expected_issue: str,
) -> None:
    outputs = _outputs()
    outputs[("nvidia-smi", GPU_QUERY, "--format=csv,noheader,nounits")] = (
        gpu_line
    )

    report = _probe(tmp_path, outputs)

    assert not report.strict_ok
    assert any(expected_issue in issue for issue in report.issues)


def test_probe_host_rejects_missing_nvidia_runtime_and_cuda_mismatch(
    tmp_path: Path,
) -> None:
    outputs = _outputs()
    outputs[("nvidia-container-cli", "info")] = (
        "NVRM version: 580.126.09\nCUDA version: 12.0\n"
    )

    report = _probe(tmp_path, outputs)

    assert not report.strict_ok
    assert any("NVIDIA container runtime" in issue for issue in report.issues)
    assert any("CUDA compatibility" in issue for issue in report.issues)


def test_probe_host_rejects_active_gpu_process_and_memory_pressure(
    tmp_path: Path,
) -> None:
    outputs = _outputs()
    outputs[
        (
            "nvidia-smi",
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader",
        )
    ] = "1234, python\n"

    report = _probe(
        tmp_path,
        outputs,
        available_memory_bytes=1_000_000,
    )

    assert not report.strict_ok
    assert any("active GPU process" in issue for issue in report.issues)
    assert any("available system memory" in issue for issue in report.issues)


def test_probe_host_requires_unified_memory_and_power_supply_attestation(
    tmp_path: Path,
) -> None:
    report = _probe(
        tmp_path,
        _outputs(),
        total_memory_bytes=1_000_000,
        power_supply_attested=False,
    )

    assert not report.strict_ok
    assert any("unified system memory" in issue for issue in report.issues)
    assert any("power supply" in issue for issue in report.issues)
