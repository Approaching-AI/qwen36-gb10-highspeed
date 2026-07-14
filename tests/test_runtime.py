from pathlib import Path

from qwen36_repro.runtime import compose_command, runtime_environment


def test_runtime_environment_uses_read_only_model_paths(tmp_path: Path) -> None:
    (tmp_path / "main").mkdir()
    (tmp_path / "draft").mkdir()
    env = runtime_environment(
        "ghcr.io/acme/qwen36@sha256:" + "a" * 64,
        tmp_path / "main",
        tmp_path / "draft",
        tmp_path / "run",
    )
    assert env["MAIN_MODEL_DIR"].endswith("/main")
    assert env["DRAFT_MODEL_DIR"].endswith("/draft")
    assert env["IMAGE_REF"].startswith("ghcr.io/")


def test_compose_commands_are_scoped_and_remove_orphans(tmp_path: Path) -> None:
    compose = tmp_path / "compose.yaml"
    assert compose_command(compose, "profile-run", "up") == [
        "docker",
        "compose",
        "-p",
        "profile-run",
        "-f",
        str(compose),
        "up",
        "-d",
        "--remove-orphans",
    ]
    assert compose_command(compose, "profile-run", "down")[-2:] == [
        "down",
        "--remove-orphans",
    ]
