from pathlib import Path

import pytest
import yaml

from qwen36_repro.private_config import (
    PrivateConfigError,
    load_private_config,
)


def test_checked_in_private_config_is_exact_and_strict() -> None:
    config = load_private_config(Path("private-validation.yaml"))

    assert config.repository == "Approaching-AI/qwen36-gb10-highspeed"
    assert config.base_image.startswith(
        "docker.io/lmsysorg/sglang@sha256:"
    )
    assert (
        config.sglang_commit
        == "5a15cde858ea09b77116212a39356f2fc51b8584"
    )
    assert config.main_directory == "Qwen3.6-35B-A3B"
    assert config.draft_directory == "Qwen3.6-35B-A3B-DFlash"
    hardware = config.hardware_spec("a" * 64)
    assert hardware.driver_pattern == r"580\.126\.09"
    assert hardware.kernel_pattern == r"6\.14\.0\-1015\-nvidia"
    assert hardware.cuda_version_pattern == r"13\.0"
    assert hardware.firmware_pattern == r"9A\.0B\.0F\.00\.1D"


def test_private_config_rejects_mutable_image_and_unknown_keys(
    tmp_path: Path,
) -> None:
    raw = yaml.safe_load(
        Path("private-validation.yaml").read_text(encoding="utf-8")
    )
    raw["runtime"]["base_image"] = "docker.io/lmsysorg/sglang:latest"
    raw["unexpected"] = True
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(PrivateConfigError):
        load_private_config(path)
