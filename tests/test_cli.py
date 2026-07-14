import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

import qwen36_repro.cli as cli
from qwen36_repro.cli import build_parser, resolve_release, run_reproduce
from qwen36_repro.lockfile import load_lock
from qwen36_repro.metrics import Evaluation


def test_parser_exposes_required_commands() -> None:
    parser = build_parser()
    help_text = parser.format_help()
    assert "reproduce" in help_text
    assert "benchmark" in help_text
    assert "verify" in help_text
    assert "check-host" in help_text


def test_reproduce_parser_has_public_contract() -> None:
    args = build_parser().parse_args(
        [
            "reproduce",
            "cache-on",
            "--release",
            "v1.0.0",
            "--source",
            "modelscope",
            "--model-root",
            "/models",
            "--verify",
        ]
    )
    assert args.profile == "cache-on"
    assert args.release == "v1.0.0"
    assert args.source == "modelscope"
    assert args.verify is True


def test_check_host_uses_selected_model_filesystem(
    tmp_path: Path,
    valid_lock: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_root = tmp_path / "external-volume" / "models"
    args = build_parser().parse_args(
        [
            "check-host",
            "--release",
            "v1.0.0-test",
            "--model-root",
            str(model_root),
        ]
    )
    observed: list[Path] = []
    monkeypatch.setattr(cli, "load_lock", lambda _path: load_lock(valid_lock))

    def fake_probe(_hardware, data_root: Path):
        observed.append(data_root)
        return SimpleNamespace(strict_ok=True, issues=())

    monkeypatch.setattr(cli, "probe_host", fake_probe)

    assert cli.run_check_host(args, root=tmp_path) == 0
    assert observed == [model_root]


def reproduce_args(
    tmp_path: Path,
    *,
    profile: str = "cache-off",
    verify: bool = False,
):
    values = [
        "reproduce",
        profile,
        "--release",
        "v1.0.0-test",
        "--model-root",
        str(tmp_path / "models"),
        "--runs-root",
        str(tmp_path / "runs"),
    ]
    if verify:
        values.append("--verify")
    return build_parser().parse_args(values)


def install_orchestration_fakes(
    monkeypatch: pytest.MonkeyPatch,
    release_lock,
    *,
    strict_ok: bool = True,
    preflight_states: tuple[bool, ...] | None = None,
    benchmark_error: Exception | None = None,
):
    calls: list[str] = []
    artifacts: list[dict[str, object]] = []
    remaining_preflight_states = list(preflight_states or ())

    def fake_load(_path: Path):
        calls.append("load")
        return release_lock

    def fake_preflight(*_args: object, **_kwargs: object):
        calls.append("preflight")
        state = (
            remaining_preflight_states.pop(0)
            if remaining_preflight_states
            else strict_ok
        )
        return SimpleNamespace(strict_ok=state, issues=("mismatch",))

    def fake_integrity(*_args: object, **_kwargs: object) -> None:
        calls.append("integrity")

    def fake_download(model, *_args: object, **_kwargs: object):
        name = "main" if model is release_lock.models["main"] else "draft"
        calls.append(f"download {name}")
        return []

    def fake_image(*_args: object, **_kwargs: object) -> None:
        calls.append("image")

    def fake_start(*_args: object, **_kwargs: object) -> None:
        calls.append("start")

    def fake_server_state(*_args: object, **_kwargs: object) -> None:
        calls.append("server state")

    def fake_benchmark(*_args: object, **_kwargs: object):
        calls.append("benchmark")
        if benchmark_error is not None:
            raise benchmark_error
        return [
            {
                "round": round_number,
                "ttft_ms": 100.0,
                "prefill_tps": 200.0,
                "decode_tps": 50.0,
            }
            for round_number in (1, 2, 3)
        ]

    def fake_evaluate(*_args: object, **_kwargs: object):
        calls.append("evaluate")
        return Evaluation(
            "REPRODUCED",
            {"ttft_ms": 100.0, "prefill_tps": 200.0, "decode_tps": 50.0},
            {"ttft_ms": 0.0, "prefill_tps": 0.0, "decode_tps": 0.0},
            {"ttft_ms": 1.0, "prefill_tps": 1.0, "decode_tps": 1.0},
        )

    def fake_stop(*_args: object, **_kwargs: object) -> None:
        calls.append("stop")

    monkeypatch.setattr(cli, "load_lock", fake_load)
    monkeypatch.setattr(cli, "verify_release_files", fake_integrity)
    monkeypatch.setattr(cli, "probe_host", fake_preflight)
    monkeypatch.setattr(cli, "download_model", fake_download)
    monkeypatch.setattr(cli, "ensure_image", fake_image)
    monkeypatch.setattr(cli, "runtime_environment", lambda *_args: {})
    monkeypatch.setattr(cli, "start", fake_start)
    monkeypatch.setattr(cli, "verify_server", fake_server_state)
    monkeypatch.setattr(cli, "run_locked_workload", fake_benchmark)
    monkeypatch.setattr(cli, "evaluate", fake_evaluate)
    monkeypatch.setattr(cli, "stop", fake_stop)
    monkeypatch.setattr(
        cli,
        "write_run_artifacts",
        lambda **kwargs: artifacts.append(kwargs),
    )
    return calls, artifacts


def test_reproduce_runs_dependencies_in_order(
    tmp_path: Path,
    valid_lock: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_lock = load_lock(valid_lock)
    calls, artifacts = install_orchestration_fakes(monkeypatch, release_lock)

    result = run_reproduce(reproduce_args(tmp_path), root=tmp_path)

    assert result == 0
    assert calls == [
        "load",
        "integrity",
        "preflight",
        "download main",
        "download draft",
        "image",
        "preflight",
        "start",
        "server state",
        "benchmark",
        "evaluate",
        "stop",
    ]
    assert artifacts[-1]["status"] == "REPRODUCED"


def test_reproduce_stops_runtime_after_benchmark_exception(
    tmp_path: Path,
    valid_lock: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_lock = load_lock(valid_lock)
    calls, artifacts = install_orchestration_fakes(
        monkeypatch,
        release_lock,
        benchmark_error=RuntimeError("benchmark failed"),
    )

    result = run_reproduce(reproduce_args(tmp_path), root=tmp_path)

    assert result == 1
    assert calls[-2:] == ["benchmark", "stop"]
    assert artifacts[-1]["error"] == "benchmark failed"


def test_non_strict_host_forces_compatibility_status(
    tmp_path: Path,
    valid_lock: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_lock = load_lock(valid_lock)
    calls, artifacts = install_orchestration_fakes(
        monkeypatch,
        release_lock,
        strict_ok=False,
    )

    result = run_reproduce(reproduce_args(tmp_path), root=tmp_path)

    assert result == 0
    assert "benchmark" in calls
    assert artifacts[-1]["status"] == "COMPATIBILITY_RUN"


def test_verify_rejects_non_strict_host_before_download(
    tmp_path: Path,
    valid_lock: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_lock = load_lock(valid_lock)
    calls, artifacts = install_orchestration_fakes(
        monkeypatch,
        release_lock,
        strict_ok=False,
    )

    result = run_reproduce(
        reproduce_args(tmp_path, verify=True),
        root=tmp_path,
    )

    assert result == 1
    assert calls == ["load", "integrity", "preflight"]
    assert artifacts[-1]["status"] == "COMPATIBILITY_RUN"


def test_verify_recaptures_host_state_immediately_before_runtime(
    tmp_path: Path,
    valid_lock: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_lock = load_lock(valid_lock)
    calls, artifacts = install_orchestration_fakes(
        monkeypatch,
        release_lock,
        preflight_states=(True, False),
    )

    result = run_reproduce(
        reproduce_args(tmp_path, verify=True),
        root=tmp_path,
    )

    assert result == 1
    assert calls == [
        "load",
        "integrity",
        "preflight",
        "download main",
        "download draft",
        "image",
        "preflight",
    ]
    assert artifacts[-1]["status"] == "COMPATIBILITY_RUN"


def test_cache_hit_workload_is_reported_but_not_evaluated(
    tmp_path: Path,
    valid_lock: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_lock = load_lock(valid_lock)
    calls, artifacts = install_orchestration_fakes(monkeypatch, release_lock)
    core_rows = [
        {
            "round": round_number,
            "ttft_ms": 100.0,
            "prefill_tps": 200.0,
            "decode_tps": 50.0,
        }
        for round_number in (1, 2, 3)
    ]
    supplemental_rows = [{"cache_hit_tps": 999.0}]

    def fake_benchmark(path: Path, *_args: object, **_kwargs: object):
        calls.append("benchmark")
        return supplemental_rows if "hit" in path.name else core_rows

    def fake_evaluate(rows, *_args: object, **_kwargs: object):
        calls.append("evaluate")
        assert rows is core_rows
        return Evaluation("REPRODUCED", {}, {}, {})

    monkeypatch.setattr(cli, "run_locked_workload", fake_benchmark)
    monkeypatch.setattr(cli, "evaluate", fake_evaluate)

    result = run_reproduce(
        reproduce_args(tmp_path, profile="cache-on"),
        root=tmp_path,
    )

    assert result == 0
    assert calls.count("benchmark") == 2
    assert artifacts[-1]["supplemental_rows"] is supplemental_rows


def test_resolve_release_reads_stable_file_and_rejects_traversal(
    tmp_path: Path,
) -> None:
    (tmp_path / "STABLE_RELEASE").write_text("v1.2.3\n", encoding="utf-8")
    assert resolve_release(None, root=tmp_path) == "v1.2.3"
    with pytest.raises(ValueError, match="invalid release"):
        resolve_release("../../private", root=tmp_path)


def test_resolve_release_reports_an_unpublished_repository(
    tmp_path: Path,
) -> None:
    (tmp_path / "STABLE_RELEASE").write_text(
        "UNRELEASED\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no stable release has been published"):
        resolve_release(None, root=tmp_path)


def test_offline_verify_never_upgrades_a_compatibility_run(
    tmp_path: Path,
    valid_lock: Path,
) -> None:
    result_dir = tmp_path / "compatibility-result"
    result_dir.mkdir()
    shutil.copyfile(valid_lock, result_dir / "release-lock.yaml")
    rows = [
        {
            "round": round_number,
            "ttft_ms": 100.0,
            "prefill_tps": 200.0,
            "decode_tps": 50.0,
        }
        for round_number in (1, 2, 3)
    ]
    (result_dir / "raw-results.json").write_text(
        json.dumps({"core": rows}),
        encoding="utf-8",
    )
    (result_dir / "summary.json").write_text(
        json.dumps(
            {
                "profile": "cache-off",
                "status": "COMPATIBILITY_RUN",
                "error": "strict host verification failed",
            }
        ),
        encoding="utf-8",
    )
    (result_dir / "environment.json").write_text(
        json.dumps({"host": {"strict_ok": False}}),
        encoding="utf-8",
    )

    args = build_parser().parse_args(["verify", str(result_dir)])
    assert cli.run_verify(args) == 0

    summary = json.loads(
        (result_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "COMPATIBILITY_RUN"
    assert summary["evaluation"]["status"] == "REPRODUCED"
    assert summary["error"] == "strict host verification failed"
