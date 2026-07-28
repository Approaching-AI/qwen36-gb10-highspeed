import json
from hashlib import sha256
from pathlib import Path

import pytest
import yaml


def load_compose(profile: str) -> dict[str, object]:
    return yaml.safe_load(
        Path(f"profiles/{profile}/compose.yaml").read_text(encoding="utf-8")
    )


def assert_certified_triton_moe_backend(values: list[str]) -> None:
    flag = "--moe-runner-backend"
    declarations = [
        value for value in values if value == flag or value.startswith(f"{flag}=")
    ]
    assert len(declarations) == 1
    assert declarations[0] == flag
    index = values.index("--moe-runner-backend")
    assert index + 1 < len(values)
    assert values[index + 1] == "triton_kernel"


def test_dockerfile_uses_digest_supplied_base_and_never_downloads_models() -> None:
    dockerfile = Path("container/Dockerfile").read_text(encoding="utf-8")
    manifest = Path("container/source-manifest.txt").read_text(encoding="utf-8")
    base_image = json.loads(manifest)["base_image"]
    combined = (dockerfile + manifest).lower()

    assert f"ARG BASE_IMAGE={base_image}" in dockerfile
    assert "FROM ${BASE_IMAGE}" in dockerfile
    assert "@sha256:" in manifest
    assert "latest" not in combined
    assert "huggingface" not in dockerfile.lower()
    assert "modelscope" not in dockerfile.lower()
    assert "git clone" not in dockerfile.lower()
    assert "--no-index" in dockerfile
    assert "https://" not in dockerfile
    assert "/" + "home/" not in combined
    assert "/" + "Users/" not in combined


def test_compose_profiles_mount_only_models_read_only_and_results_writable() -> None:
    for profile in ("cache-on", "cache-off"):
        compose = load_compose(profile)
        service = compose["services"]["server"]
        assert service["image"] == "${IMAGE_REF}"
        assert service["network_mode"] == "host"
        assert service["gpus"] == "all"
        assert service["ipc"] == "host"
        assert service["volumes"] == [
            "${MAIN_MODEL_DIR}:/models/main:ro",
            "${DRAFT_MODEL_DIR}:/models/draft:ro",
            "${RUN_DIR}:/results",
        ]
        assert service["restart"] == "no"


def test_compose_commands_match_imported_ordered_arguments() -> None:
    for profile in ("cache-on", "cache-off"):
        imported = yaml.safe_load(
            Path(f"profiles/{profile}/profile.yaml").read_text(
                encoding="utf-8"
            )
        )
        service = load_compose(profile)["services"]["server"]
        assert service["command"] == imported["arguments"]
    on_command = load_compose("cache-on")["services"]["server"]["command"]
    off_command = load_compose("cache-off")["services"]["server"]["command"]
    assert "--disable-radix-cache" not in on_command
    assert "--disable-radix-cache" in off_command


def test_runtime_image_carries_license_material_and_ignores_build_debris() -> None:
    dockerfile = Path("container/Dockerfile").read_text(encoding="utf-8")
    assert "COPY licenses/ /opt/qwen36/licenses/" in dockerfile
    assert "COPY licenses/ /opt/qwen36/source/licenses/" in dockerfile
    assert Path("container/licenses/PROJECT-LICENSE").read_bytes() == Path(
        "LICENSE"
    ).read_bytes()
    assert Path("container/licenses/NOTICE").read_bytes() == Path(
        "NOTICE"
    ).read_bytes()
    triton_license = Path("container/licenses/TRITON-LICENSE")
    assert sha256(triton_license.read_bytes()).hexdigest() == (
        "92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946"
    )

    ignored = set(
        Path("container/.dockerignore").read_text(encoding="utf-8").splitlines()
    )
    assert {"__pycache__/", "*.py[cod]", ".DS_Store"} <= ignored

    manifest = json.loads(Path("container/source-manifest.txt").read_text())
    entries = {item["path"]: item for item in manifest["files"]}
    for filename in ("PROJECT-LICENSE", "NOTICE", "TRITON-LICENSE"):
        relative = f"licenses/{filename}"
        assert entries[relative]["source_sha256"] == sha256(
            Path("container", relative).read_bytes()
        ).hexdigest()
        assert entries[relative]["installed_path"] == (
            f"/opt/qwen36/licenses/{filename}"
        )


def test_v1_bf16_profiles_keep_the_certified_triton_moe_backend() -> None:
    for name in ("cache-on", "cache-off"):
        profile = yaml.safe_load(
            Path(f"profiles/{name}/profile.yaml").read_text(encoding="utf-8")
        )
        compose = yaml.safe_load(
            Path(f"profiles/{name}/compose.yaml").read_text(encoding="utf-8")
        )
        profile_args = profile["arguments"]
        compose_args = compose["services"]["server"]["command"]
        for values in (profile_args, compose_args):
            assert_certified_triton_moe_backend(values)


@pytest.mark.parametrize(
    "values",
    [
        [
            "--moe-runner-backend",
            "triton_kernel",
            "--moe-runner-backend",
            "nvfp4",
        ],
        [
            "--moe-runner-backend",
            "triton_kernel",
            "--moe-runner-backend=nvfp4",
        ],
        ["--moe-runner-backend=triton_kernel"],
    ],
)
def test_certified_triton_moe_backend_rejects_alternate_declarations(
    values: list[str],
) -> None:
    with pytest.raises(AssertionError):
        assert_certified_triton_moe_backend(values)
