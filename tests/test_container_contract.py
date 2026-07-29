import json
from hashlib import sha256
from pathlib import Path
import re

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
    assert "apt-get" not in dockerfile
    assert set(re.findall(r"https://[^\"']+", dockerfile)) == {
        (
            "https://ports.ubuntu.com/ubuntu-ports/pool/main/o/openssl/"
            "libssl3t64_3.0.13-0ubuntu3.11_arm64.deb"
        ),
        (
            "https://ports.ubuntu.com/ubuntu-ports/pool/main/o/openssl/"
            "openssl_3.0.13-0ubuntu3.11_arm64.deb"
        ),
    }
    assert "/" + "home/" not in combined
    assert "/" + "Users/" not in combined


def test_security_downloads_are_hash_locked_without_vendored_binaries() -> None:
    dockerfile = Path("container/Dockerfile").read_text(encoding="utf-8")
    requirements = Path("container/security-requirements.txt").read_text()
    expected_deb_hashes = {
        "0cb6e139be61990a5fd8a8c17a428a8035c5870b11e359c93a088c22fc637a49",
        "98961f09af294bdfb96a8a9418d48cba89efc9d2a7460975904484106071ae79",
    }
    expected_wheel_hashes = {
        "d9c7f76c0673154f044e9d78c8655fb4213f6ca31a836df48b40fe5d187717b9",
        "deda9277cfd454080ec40b207fb6df82206a3a2688735233cdcd8d3d565f088b",
        "ff6d3f776f16878c894e52e107296ffc890e913c611b1a4ec6c44e2821fe2e23",
        "c7372aae11c3c3f26a42df7bd626cec2f47d03483d261d369516a615a53714c6",
    }

    assert not Path("container/vendor/security").exists()
    assert "vendor/security" not in dockerfile
    assert "sha256sum --check --strict" in dockerfile
    assert expected_deb_hashes <= set(re.findall(r"\b[0-9a-f]{64}\b", dockerfile))
    assert {
        line.split("sha256:", 1)[1]
        for line in requirements.splitlines()
        if "--hash=sha256:" in line
    } == expected_wheel_hashes
    assert "attempt=1;" in dockerfile
    assert 'if [ "$attempt" -ge 3 ]; then exit 1; fi;' in dockerfile
    assert "attempt=$((attempt + 1));" in dockerfile


def test_text_runtime_removes_unused_media_and_codegen_packages() -> None:
    dockerfile = Path("container/Dockerfile").read_text(encoding="utf-8")
    manifest = Path("container/source-manifest.txt").read_text(encoding="utf-8")
    requirements = Path("container/security-requirements.txt").read_text(
        encoding="utf-8"
    )

    for package in (
        "datamodel-code-generator",
        "opencv-python",
        "opencv-python-headless",
        "av",
        "decord",
        "decord2",
    ):
        assert package in dockerfile
    for package in ("opencv-python-headless", "av==", "decord2"):
        assert package not in requirements
    assert "relink_ffmpeg" not in dockerfile
    assert "relink_ffmpeg" not in manifest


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
