from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace


def load_tool():
    path = Path("tools/capture_candidate_host.py")
    spec = importlib.util.spec_from_file_location("capture_candidate_host", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_candidate_hardware_document_pins_real_host_and_identity_salt() -> None:
    tool = load_tool()
    report = SimpleNamespace(
        strict_ok=True,
        accelerator="NVIDIA GB10",
        driver="580.126.09",
        kernel="6.8.0-1032-nvidia",
        cuda_version="13.0",
        firmware_version="9A.0B.0F.00.1D",
        hardware_fingerprint_sha256="a" * 64,
    )

    document = tool.hardware_document(report, "c" * 64)
    spec = tool.hardware_spec(document)

    assert document["accelerator_pattern"] == r"(?:NVIDIA GB10|DGX Spark)"
    assert document["driver_pattern"] == r"580\.126\.09"
    assert document["kernel_pattern"] == r"6\.8\.0\-1032\-nvidia"
    assert document["cuda_version_pattern"] == r"13\.0"
    assert document["firmware_pattern"] == r"9A\.0B\.0F\.00\.1D"
    assert document["device_identity_salt"] == "c" * 64
    assert document["fingerprint_sha256"] == "a" * 64
    assert spec.device_identity_salt == "c" * 64
    assert spec.minimum_memory_mib == 120000
