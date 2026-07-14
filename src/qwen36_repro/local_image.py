from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess

from .private_config import PrivateValidationConfig


Run = Callable[[list[str]], None]
Capture = Callable[[list[str]], str]
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


@dataclass(frozen=True)
class LocalImage:
    ref: str
    image_id: str
    labels: dict[str, str]


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def _capture(command: list[str]) -> str:
    return subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=True,
    ).stdout


def build_local_image(
    root: Path,
    config: PrivateValidationConfig,
    commit: str,
    *,
    run: Run = _run,
    capture: Capture = _capture,
) -> LocalImage:
    if not COMMIT_RE.fullmatch(commit):
        raise ValueError(
            "commit must contain 40 lowercase hex characters"
        )
    root = root.resolve(strict=True)
    context = root / "container"
    dockerfile = context / "Dockerfile"
    if not dockerfile.is_file():
        raise FileNotFoundError(dockerfile)

    ref = f"qwen36-gb10-highspeed:private-{commit[:12]}"
    source = f"https://github.com/{config.repository}"
    run(
        [
            "docker",
            "build",
            "--pull",
            "--no-cache",
            "--file",
            str(dockerfile),
            "--tag",
            ref,
            "--build-arg",
            f"BASE_IMAGE={config.base_image}",
            "--build-arg",
            f"SOURCE_REPOSITORY={source}",
            "--build-arg",
            f"SOURCE_COMMIT={commit}",
            "--build-arg",
            f"SGLANG_COMMIT={config.sglang_commit}",
            "--build-arg",
            f"RELEASE_VERSION={config.release_version}",
            str(context),
        ]
    )
    image_id = capture(
        [
            "docker",
            "image",
            "inspect",
            ref,
            "--format",
            "{{.Id}}",
        ]
    ).strip()
    labels_raw = capture(
        [
            "docker",
            "image",
            "inspect",
            ref,
            "--format",
            "{{json .Config.Labels}}",
        ]
    )
    labels_value = json.loads(labels_raw)
    if not isinstance(labels_value, dict):
        raise RuntimeError("image labels must be a JSON object")
    labels = {
        str(key): str(value)
        for key, value in labels_value.items()
    }
    expected = {
        "org.opencontainers.image.source": source,
        "org.opencontainers.image.revision": commit,
        "io.qwen36.base.image": config.base_image,
        "io.qwen36.sglang.commit": config.sglang_commit,
    }
    if not IMAGE_ID_RE.fullmatch(image_id):
        raise RuntimeError(f"invalid local image ID: {image_id}")
    mismatches = [
        key
        for key, value in expected.items()
        if labels.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(f"image label mismatch: {mismatches}")

    run(
        [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "python3",
            ref,
            "/opt/qwen36/verify_image.py",
            "postinstall",
        ]
    )
    return LocalImage(ref, image_id, labels)
