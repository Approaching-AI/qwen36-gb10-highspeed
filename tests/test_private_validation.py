from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

import qwen36_repro.private_validation as private


def run_git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()


def make_tiny_model(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}\n", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")


def stable_rows() -> list[dict[str, float]]:
    return [
        {
            "round": round_number,
            "ttft_ms": 100.0,
            "prefill_tps": 200.0,
            "decode_tps": 70.0,
        }
        for round_number in (1, 2, 3)
    ]


def test_parser_requires_model_root_and_supports_all_profiles() -> None:
    args = private.build_parser().parse_args(
        ["--model-root", "/models", "--profiles", "all"]
    )

    assert args.model_root == Path("/models")
    assert args.profiles == "all"


def test_repository_state_requires_clean_main_and_expected_origin(
    tmp_path: Path,
) -> None:
    run_git(tmp_path, "init", "-b", "main")
    run_git(tmp_path, "config", "user.name", "Test User")
    run_git(tmp_path, "config", "user.email", "test@example.invalid")
    (tmp_path / "tracked.txt").write_text("tracked\n", encoding="utf-8")
    run_git(tmp_path, "add", "tracked.txt")
    run_git(tmp_path, "commit", "-m", "initial")
    run_git(
        tmp_path,
        "remote",
        "add",
        "origin",
        "git@github.com:Approaching-AI/qwen36-gb10-highspeed.git",
    )

    commit, branch = private.repository_state(tmp_path)

    assert commit == run_git(tmp_path, "rev-parse", "HEAD")
    assert branch == "main"
    (tmp_path / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="clean worktree"):
        private.repository_state(tmp_path)


def test_generate_model_manifests_hashes_both_model_directories(
    tmp_path: Path,
) -> None:
    model_root = tmp_path / "models"
    main_directory = "Qwen3.6-35B-A3B"
    draft_directory = "Qwen3.6-35B-A3B-DFlash"
    make_tiny_model(model_root / main_directory)
    make_tiny_model(model_root / draft_directory)
    output = tmp_path / "manifests"

    result = private.generate_model_manifests(
        Path.cwd(),
        model_root,
        output,
        main_directory,
        draft_directory,
    )

    assert set(result) == {"main", "draft"}
    assert all(len(value) == 64 for value in result.values())
    assert (output / "main.yaml").is_file()
    assert (output / "draft.yaml").is_file()


def test_manifest_set_rejects_changed_second_hash() -> None:
    with pytest.raises(RuntimeError, match="model manifest changed"):
        private.assert_manifest_set_equal(
            {"main": "a", "draft": "b"},
            {"main": "a", "draft": "c"},
        )


def test_private_validation_runs_both_profiles_and_cleans_each(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    root = tmp_path / "repo"
    root.mkdir()
    (root / "private-validation.yaml").write_text(
        Path("private-validation.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    model_root = tmp_path / "models"
    for name in (
        "Qwen3.6-35B-A3B",
        "Qwen3.6-35B-A3B-DFlash",
    ):
        (model_root / name).mkdir(parents=True)

    monkeypatch.setattr(
        private,
        "repository_state",
        lambda _root: ("a" * 40, "main"),
    )
    monkeypatch.setattr(
        private,
        "probe_host",
        lambda *_args, **_kwargs: SimpleNamespace(
            strict_ok=True,
            issues=(),
        ),
    )
    monkeypatch.setattr(
        private,
        "generate_model_manifests",
        lambda *_args, **_kwargs: calls.append("manifests")
        or {"main": "1", "draft": "2"},
    )
    monkeypatch.setattr(
        private,
        "build_local_image",
        lambda *_args, **_kwargs: SimpleNamespace(
            ref="image",
            image_id="sha256:" + "b" * 64,
            labels={},
        ),
    )
    monkeypatch.setattr(
        private,
        "start",
        lambda *_args, **_kwargs: calls.append("start"),
    )
    monkeypatch.setattr(
        private,
        "verify_server",
        lambda profile, *_args, **_kwargs: calls.append(
            f"verify {profile}"
        )
        or {},
    )

    def fake_workload(
        profile: str,
        supplemental: bool,
        *_args: object,
        **_kwargs: object,
    ) -> list[dict[str, float]]:
        suffix = "-hit" if supplemental else ""
        calls.append(f"benchmark {profile}{suffix}")
        return stable_rows()

    monkeypatch.setattr(private, "run_workload", fake_workload)
    monkeypatch.setattr(
        private,
        "stop",
        lambda *_args, **_kwargs: calls.append("stop"),
    )
    args = private.build_parser().parse_args(
        [
            "--model-root",
            str(model_root),
            "--runs-root",
            str(tmp_path / "runs"),
            "--profiles",
            "all",
        ]
    )

    assert private.run_private_validation(args, root=root) == 0
    assert calls == [
        "manifests",
        "manifests",
        "start",
        "verify cache-on",
        "benchmark cache-on",
        "benchmark cache-on-hit",
        "stop",
        "start",
        "verify cache-off",
        "benchmark cache-off",
        "stop",
    ]


def test_private_validation_stops_after_benchmark_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    (tmp_path / "main").mkdir()
    (tmp_path / "draft").mkdir()
    monkeypatch.setattr(private, "runtime_environment", lambda *_args: {})
    monkeypatch.setattr(
        private,
        "start",
        lambda *_args, **_kwargs: calls.append("start"),
    )
    monkeypatch.setattr(
        private,
        "verify_server",
        lambda *_args, **_kwargs: {},
    )

    def fail_workload(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("benchmark failed")

    monkeypatch.setattr(private, "run_workload", fail_workload)
    monkeypatch.setattr(
        private,
        "stop",
        lambda *_args, **_kwargs: calls.append("stop"),
    )

    with pytest.raises(RuntimeError, match="benchmark failed"):
        private._run_profile(
            "cache-on",
            "local-image",
            tmp_path,
            "main",
            "draft",
            tmp_path / "run",
            {"strict_ok": True, "issues": []},
            root=Path.cwd(),
        )

    assert calls == ["start", "stop"]
