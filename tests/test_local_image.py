from pathlib import Path

import pytest

from qwen36_repro.local_image import build_local_image
from qwen36_repro.private_config import load_private_config


def make_container_context(root: Path) -> None:
    context = root / "container"
    context.mkdir()
    (context / "Dockerfile").write_text(
        "FROM scratch\n",
        encoding="utf-8",
    )


def test_local_image_is_built_without_cache_and_verified(
    tmp_path: Path,
) -> None:
    config = load_private_config(Path("private-validation.yaml"))
    commands: list[list[str]] = []
    make_container_context(tmp_path)

    def run(command: list[str]) -> None:
        commands.append(command)

    def capture(command: list[str]) -> str:
        commands.append(command)
        if "{{.Id}}" in command:
            return "sha256:" + "b" * 64 + "\n"
        return (
            '{"org.opencontainers.image.revision":"'
            + "a" * 40
            + '","org.opencontainers.image.source":"https://github.com/'
            + 'Approaching-AI/qwen36-gb10-highspeed",'
            + '"io.qwen36.base.image":"'
            + config.base_image
            + '","io.qwen36.sglang.commit":"'
            + config.sglang_commit
            + '"}\n'
        )

    result = build_local_image(
        tmp_path,
        config,
        "a" * 40,
        run=run,
        capture=capture,
    )

    build = commands[0]
    assert build[:3] == ["docker", "build", "--pull"]
    assert "--no-cache" in build
    assert result.image_id == "sha256:" + "b" * 64
    assert any(
        "/opt/qwen36/verify_image.py" in item
        for item in commands[-1]
    )


def test_local_image_rejects_wrong_revision_label(
    tmp_path: Path,
) -> None:
    config = load_private_config(Path("private-validation.yaml"))
    make_container_context(tmp_path)

    def capture(command: list[str]) -> str:
        if "{{.Id}}" in command:
            return "sha256:" + "b" * 64 + "\n"
        return "{}\n"

    with pytest.raises(RuntimeError, match="label mismatch"):
        build_local_image(
            tmp_path,
            config,
            "a" * 40,
            run=lambda _command: None,
            capture=capture,
        )
