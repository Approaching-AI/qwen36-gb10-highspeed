from __future__ import annotations

from collections.abc import Callable
import json
import subprocess

from .lockfile import ImageSpec


Runner = Callable[[list[str]], str]


def _run(command: list[str]) -> str:
    return subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=True,
    ).stdout


def ensure_image(image: ImageSpec, *, runner: Runner = _run) -> None:
    runner(
        [
            "cosign",
            "verify",
            "--certificate-identity",
            image.cosign_identity,
            "--certificate-oidc-issuer",
            image.oidc_issuer,
            image.ref,
        ]
    )
    runner(["docker", "pull", image.ref])
    digests_raw = runner(
        [
            "docker",
            "image",
            "inspect",
            image.ref,
            "--format",
            "{{json .RepoDigests}}",
        ]
    )
    digests = (
        json.loads(digests_raw)
        if digests_raw.lstrip().startswith("[")
        else [digests_raw.strip()]
    )
    expected_digest = image.ref.rsplit("@", 1)[1]
    if not any(
        isinstance(item, str)
        and item.rsplit("@", 1)[-1] == expected_digest
        for item in digests
    ):
        raise RuntimeError(
            f"pulled image does not expose expected digest {expected_digest}"
        )
