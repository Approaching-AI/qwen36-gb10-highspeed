from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import yaml

from .lockfile import (
    GB10_ACCELERATOR_PATTERN,
    HardwareSpec,
    STRICT_CUDA_VERSION,
    STRICT_MAXIMUM_TEMPERATURE_C,
    STRICT_MINIMUM_AVAILABLE_MEMORY_BYTES,
    STRICT_MINIMUM_FREE_BYTES,
    STRICT_MINIMUM_MEMORY_MIB,
    STRICT_POWER_SUPPLY_REQUIREMENT,
    validate_strict_hardware_spec,
)


SHA256_IMAGE_RE = re.compile(
    r"^[a-z0-9./_-]+@sha256:[0-9a-f]{64}$"
)
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class PrivateConfigError(ValueError):
    pass


@dataclass(frozen=True)
class PrivateValidationConfig:
    repository: str
    base_image: str
    sglang_commit: str
    release_version: str
    hardware_values: dict[str, object]
    main_directory: str
    draft_directory: str
    profiles: tuple[str, ...]

    def hardware_spec(self, salt: str) -> HardwareSpec:
        values = self.hardware_values
        spec = HardwareSpec(
            os=str(values["os"]),
            architecture=str(values["architecture"]),
            accelerator_pattern=str(values["accelerator_pattern"]),
            driver_pattern=re.escape(str(values["driver"])),
            kernel_pattern=re.escape(str(values["kernel"])),
            minimum_free_bytes=int(values["minimum_free_bytes"]),
            cuda_version_pattern=re.escape(str(values["cuda"])),
            firmware_pattern=re.escape(str(values["firmware"])),
            minimum_memory_mib=int(values["minimum_memory_mib"]),
            minimum_available_memory_bytes=int(
                values["minimum_available_memory_bytes"]
            ),
            maximum_temperature_c=int(values["maximum_temperature_c"]),
            require_nvidia_container_runtime=True,
            power_supply_requirement=str(
                values["power_supply_requirement"]
            ),
            device_identity_salt=salt,
        )
        validate_strict_hardware_spec(spec)
        return spec


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise PrivateConfigError(f"{label} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _exact_keys(
    value: dict[str, object],
    expected: set[str],
    label: str,
) -> None:
    if set(value) != expected:
        raise PrivateConfigError(
            f"{label} keys must equal {sorted(expected)}"
        )


def load_private_config(path: Path) -> PrivateValidationConfig:
    try:
        raw = _mapping(
            yaml.safe_load(path.read_text(encoding="utf-8")),
            "root",
        )
    except (OSError, yaml.YAMLError) as error:
        raise PrivateConfigError(
            f"unable to read private config: {path}"
        ) from error
    _exact_keys(
        raw,
        {
            "schema_version",
            "repository",
            "runtime",
            "hardware",
            "models",
            "profiles",
        },
        "root",
    )
    if raw["schema_version"] != 1:
        raise PrivateConfigError("schema_version must equal one")

    runtime = _mapping(raw["runtime"], "runtime")
    _exact_keys(
        runtime,
        {"base_image", "sglang_commit", "release_version"},
        "runtime",
    )
    base_image = str(runtime["base_image"])
    commit = str(runtime["sglang_commit"])
    if not SHA256_IMAGE_RE.fullmatch(
        base_image
    ) or not COMMIT_RE.fullmatch(commit):
        raise PrivateConfigError(
            "runtime must use immutable image and commit values"
        )

    hardware = _mapping(raw["hardware"], "hardware")
    _exact_keys(
        hardware,
        {
            "os",
            "architecture",
            "accelerator_pattern",
            "driver",
            "kernel",
            "cuda",
            "firmware",
            "minimum_free_bytes",
            "minimum_memory_mib",
            "minimum_available_memory_bytes",
            "maximum_temperature_c",
            "power_supply_requirement",
        },
        "hardware",
    )

    models = _mapping(raw["models"], "models")
    _exact_keys(models, {"main", "draft"}, "models")
    main = _mapping(models["main"], "models.main")
    draft = _mapping(models["draft"], "models.draft")
    _exact_keys(main, {"directory"}, "models.main")
    _exact_keys(draft, {"directory"}, "models.draft")

    profiles = (
        tuple(str(item) for item in raw["profiles"])
        if isinstance(raw["profiles"], list)
        else ()
    )
    if profiles != ("cache-on", "cache-off"):
        raise PrivateConfigError(
            "profiles must be cache-on followed by cache-off"
        )

    config = PrivateValidationConfig(
        repository=str(raw["repository"]),
        base_image=base_image,
        sglang_commit=commit,
        release_version=str(runtime["release_version"]),
        hardware_values=hardware,
        main_directory=str(main["directory"]),
        draft_directory=str(draft["directory"]),
        profiles=profiles,
    )
    if config.repository != "Approaching-AI/qwen36-gb10-highspeed":
        raise PrivateConfigError("unexpected repository identity")

    spec = config.hardware_spec("a" * 64)
    if (
        spec.accelerator_pattern != GB10_ACCELERATOR_PATTERN
        or spec.cuda_version_pattern != re.escape(STRICT_CUDA_VERSION)
        or spec.minimum_free_bytes != STRICT_MINIMUM_FREE_BYTES
        or spec.minimum_memory_mib != STRICT_MINIMUM_MEMORY_MIB
        or spec.minimum_available_memory_bytes
        != STRICT_MINIMUM_AVAILABLE_MEMORY_BYTES
        or spec.maximum_temperature_c != STRICT_MAXIMUM_TEMPERATURE_C
        or spec.power_supply_requirement
        != STRICT_POWER_SUPPLY_REQUIREMENT
    ):
        raise PrivateConfigError(
            "private hardware thresholds are not strict"
        )
    return config
