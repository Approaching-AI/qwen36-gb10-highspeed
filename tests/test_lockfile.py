from pathlib import Path

import pytest
import yaml

from qwen36_repro.lockfile import (
    LockValidationError,
    load_lock,
    verify_release_files,
)


def test_load_lock_requires_both_profiles(valid_lock: Path) -> None:
    lock = load_lock(valid_lock)
    assert set(lock.profiles) == {"cache-on", "cache-off"}
    assert lock.models["main"].sources["modelscope"].revision == "b" * 40


def test_load_lock_rejects_floating_revision(valid_lock: Path) -> None:
    data = yaml.safe_load(valid_lock.read_text(encoding="utf-8"))
    data["models"]["main"]["sources"]["huggingface"]["revision"] = "main"
    valid_lock.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(LockValidationError, match="40-character commit"):
        load_lock(valid_lock)


def test_load_lock_rejects_tag_only_image(valid_lock: Path) -> None:
    data = yaml.safe_load(valid_lock.read_text(encoding="utf-8"))
    data["profiles"]["cache-on"]["image"]["ref"] = (
        "ghcr.io/acme/qwen36:latest"
    )
    valid_lock.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(LockValidationError, match="immutable GHCR digest"):
        load_lock(valid_lock)


def test_load_lock_requires_candidate_workflow_identity(valid_lock: Path) -> None:
    data = yaml.safe_load(valid_lock.read_text())
    data["profiles"]["cache-on"]["image"]["cosign_identity"] = (
        "https://github.com/acme/qwen36/.github/workflows/"
        "release.yml@refs/tags/v1.0.0-test"
    )
    valid_lock.write_text(yaml.safe_dump(data))

    with pytest.raises(LockValidationError, match="candidate workflow"):
        load_lock(valid_lock)


def test_load_lock_requires_strict_gb10_preflight_fields(
    valid_lock: Path,
) -> None:
    data = yaml.safe_load(valid_lock.read_text())
    data["hardware"].pop("firmware_pattern")
    valid_lock.write_text(yaml.safe_dump(data))

    with pytest.raises(LockValidationError, match="hardware"):
        load_lock(valid_lock)


def test_load_lock_requires_valid_device_identity_salt(
    valid_lock: Path,
) -> None:
    data = yaml.safe_load(valid_lock.read_text())
    data["hardware"]["device_identity_salt"] = "predictable"
    valid_lock.write_text(yaml.safe_dump(data))

    with pytest.raises(LockValidationError, match="device_identity_salt"):
        load_lock(valid_lock)


def test_load_lock_rejects_broad_accelerator_pattern(
    valid_lock: Path,
) -> None:
    data = yaml.safe_load(valid_lock.read_text())
    data["hardware"]["accelerator_pattern"] = ".*"
    valid_lock.write_text(yaml.safe_dump(data))

    with pytest.raises(LockValidationError, match="exact GB10"):
        load_lock(valid_lock)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("driver_pattern", ".*"),
        ("driver_pattern", r"580\.preview"),
        ("kernel_pattern", ".*"),
        ("cuda_version_pattern", ".*"),
        ("firmware_pattern", ".*"),
        ("minimum_free_bytes", 1),
        ("minimum_memory_mib", 1),
        ("minimum_available_memory_bytes", 1),
        ("maximum_temperature_c", 100),
        ("power_supply_requirement", "any adapter"),
    ],
)
def test_load_lock_rejects_weakened_strict_hardware_contract(
    valid_lock: Path,
    field: str,
    value: object,
) -> None:
    data = yaml.safe_load(valid_lock.read_text())
    data["hardware"][field] = value
    valid_lock.write_text(yaml.safe_dump(data))

    with pytest.raises(LockValidationError, match="strict GB10"):
        load_lock(valid_lock)


def test_load_lock_requires_a_pinned_execution_file_manifest(
    valid_lock: Path,
) -> None:
    data = yaml.safe_load(valid_lock.read_text(encoding="utf-8"))
    del data["provenance"]["integrity"]
    valid_lock.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(LockValidationError, match="integrity"):
        load_lock(valid_lock)


def test_verify_release_files_rejects_modified_execution_code(
    tmp_path: Path,
    valid_lock: Path,
) -> None:
    protected = tmp_path / "benchmark" / "runner" / "client.py"
    protected.parent.mkdir(parents=True)
    protected.write_text("original\n", encoding="utf-8")
    from hashlib import sha256

    data = yaml.safe_load(valid_lock.read_text(encoding="utf-8"))
    data["provenance"]["integrity"]["files"] = [
        {
            "path": "benchmark/runner/client.py",
            "sha256": sha256(protected.read_bytes()).hexdigest(),
        }
    ]
    valid_lock.write_text(yaml.safe_dump(data), encoding="utf-8")
    lock = load_lock(valid_lock)
    verify_release_files(lock, tmp_path)

    protected.write_text("modified\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="integrity mismatch"):
        verify_release_files(lock, tmp_path)
