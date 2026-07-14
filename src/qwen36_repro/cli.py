from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from uuid import uuid4

from .download import download_model, file_sha256
from .host import probe_host
from .image import ensure_image
from .lockfile import ProfileSpec, load_lock, verify_release_files
from .metrics import Evaluation, evaluate
from .report import redact, redact_tree, write_json
from .runtime import runtime_environment, start, stop
from .server_state import verify_server


REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_RE = re.compile(r"^v[0-9A-Za-z][0-9A-Za-z._-]*$")
SUCCESS_STATUSES = {
    "REPRODUCED",
    "PERFORMANCE_PASS_BASELINE_DIVERGENCE",
    "COMPATIBILITY_RUN",
}


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("profile", choices=("cache-on", "cache-off"))
    parser.add_argument("--release")
    parser.add_argument(
        "--source",
        choices=("auto", "huggingface", "modelscope"),
        default="auto",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(".data/models"),
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qwen36-repro")
    subparsers = parser.add_subparsers(dest="command", required=True)
    reproduce = subparsers.add_parser("reproduce")
    add_common(reproduce)
    reproduce.add_argument("--verify", action="store_true")
    benchmark = subparsers.add_parser("benchmark")
    add_common(benchmark)
    verify = subparsers.add_parser("verify")
    verify.add_argument("result_dir", type=Path)
    host = subparsers.add_parser("check-host")
    host.add_argument("--release")
    host.add_argument(
        "--model-root",
        type=Path,
        default=Path(".data/models"),
    )
    return parser


def resolve_release(
    requested: str | None,
    *,
    root: Path = REPO_ROOT,
) -> str:
    release = requested
    if release is None:
        stable_path = root / "STABLE_RELEASE"
        release = stable_path.read_text(encoding="utf-8").strip()
    if release == "UNRELEASED":
        raise ValueError(
            "no stable release has been published; use a certified tag that "
            "contains releases/<version>/release-lock.yaml"
        )
    if not release or not RELEASE_RE.fullmatch(release):
        raise ValueError(f"invalid release name: {release!r}")
    return release


def _release_lock_path(root: Path, release: str) -> Path:
    return root / "releases" / release / "release-lock.yaml"


def _new_run_dir(runs_root: Path, profile: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = runs_root / f"{timestamp}-{profile}-{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def run_locked_workload(
    workload_path: Path,
    output_path: Path,
    expected_sha256: str,
    *,
    root: Path = REPO_ROOT,
) -> list[dict[str, float]]:
    actual_sha256 = file_sha256(workload_path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"workload hash mismatch for {workload_path}: {actual_sha256}"
        )
    subprocess.run(
        [
            sys.executable,
            str(root / "benchmark" / "runner" / "client.py"),
            "--workload",
            str(workload_path),
            "--output",
            str(output_path),
        ],
        check=True,
    )
    raw = json.loads(output_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not all(
        isinstance(row, dict) for row in raw
    ):
        raise RuntimeError("benchmark output must be a list of rows")
    return raw


def _as_public_dict(value: object) -> dict[str, object]:
    if is_dataclass(value) and not isinstance(value, type):
        raw = asdict(value)
    elif hasattr(value, "__dict__"):
        raw = vars(value)
    elif isinstance(value, dict):
        raw = value
    else:
        return {"value": str(value)}
    return {str(key): item for key, item in raw.items()}


def write_run_artifacts(
    *,
    run_dir: Path,
    lock_path: Path,
    release: str,
    profile: str,
    host_report: object,
    raw_rows: list[dict[str, float]],
    supplemental_rows: list[dict[str, float]] | None,
    evaluation: Evaluation | None,
    status: str,
    error: str | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        run_dir / "environment.json",
        {
            "release": release,
            "profile": profile,
            "host": _as_public_dict(host_report),
        },
    )
    if lock_path.is_file():
        shutil.copyfile(lock_path, run_dir / "release-lock.yaml")
    write_json(
        run_dir / "raw-results.json",
        {"core": raw_rows, "supplemental": supplemental_rows},
    )
    summary: dict[str, object] = {
        "release": release,
        "profile": profile,
        "status": status,
        "evaluation": evaluation.to_dict() if evaluation else None,
        "error": redact(error) if error else None,
    }
    write_json(run_dir / "summary.json", summary)
    requests = "".join(
        json.dumps(redact_tree(row), sort_keys=True) + "\n"
        for row in raw_rows
    )
    (run_dir / "requests.jsonl").write_text(requests, encoding="utf-8")
    (run_dir / "server.log").touch(exist_ok=True)

    medians = evaluation.medians if evaluation else {}
    lines = [
        "# Qwen3.6 GB10 reproduction report",
        "",
        f"- Release: `{release}`",
        f"- Profile: `{profile}`",
        f"- Status: `{status}`",
    ]
    for metric in ("ttft_ms", "prefill_tps", "decode_tps"):
        if metric in medians:
            lines.append(f"- {metric}: `{medians[metric]:.6f}`")
    if error:
        lines.extend(("", f"Error: {redact(error)}"))
    (run_dir / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _exit_code(status: str) -> int:
    if status in SUCCESS_STATUSES:
        return 0
    if status == "INVALID_RUN":
        return 2
    return 1


def run_reproduce(
    args: argparse.Namespace,
    *,
    root: Path = REPO_ROOT,
) -> int:
    release = resolve_release(args.release, root=root)
    lock_path = _release_lock_path(root, release)
    release_lock = load_lock(lock_path)
    if release_lock.release != release:
        raise RuntimeError(
            f"release lock names {release_lock.release}, expected {release}"
        )
    verify_release_files(release_lock, root)
    profile: ProfileSpec = release_lock.profiles[args.profile]
    run_dir = _new_run_dir(args.runs_root, args.profile)
    host_report = probe_host(release_lock.hardware, args.model_root)

    if args.verify and not host_report.strict_ok:
        message = "strict host verification failed: " + "; ".join(
            host_report.issues
        )
        write_run_artifacts(
            run_dir=run_dir,
            lock_path=lock_path,
            release=release,
            profile=args.profile,
            host_report=host_report,
            raw_rows=[],
            supplemental_rows=None,
            evaluation=None,
            status="COMPATIBILITY_RUN",
            error=message,
        )
        print(message, file=sys.stderr)
        return 1

    download_model(
        release_lock.models["main"],
        args.model_root,
        args.source,
    )
    download_model(
        release_lock.models["draft"],
        args.model_root,
        args.source,
    )
    ensure_image(profile.image)
    host_report = probe_host(release_lock.hardware, args.model_root)

    if args.verify and not host_report.strict_ok:
        message = "strict host verification failed before runtime: " + "; ".join(
            host_report.issues
        )
        write_run_artifacts(
            run_dir=run_dir,
            lock_path=lock_path,
            release=release,
            profile=args.profile,
            host_report=host_report,
            raw_rows=[],
            supplemental_rows=None,
            evaluation=None,
            status="COMPATIBILITY_RUN",
            error=message,
        )
        print(message, file=sys.stderr)
        return 1

    main_dir = args.model_root / release_lock.models["main"].directory
    draft_dir = args.model_root / release_lock.models["draft"].directory
    env = runtime_environment(
        profile.image.ref,
        main_dir,
        draft_dir,
        run_dir,
    )
    compose_file = root / profile.compose_file
    project = f"qwen36-{args.profile}-{run_dir.name[-8:]}"
    runtime_attempted = False
    raw_rows: list[dict[str, float]] = []
    supplemental_rows: list[dict[str, float]] | None = None
    evaluation: Evaluation | None = None
    try:
        runtime_attempted = True
        start(
            compose_file,
            project,
            env,
            profile.health_url,
        )
        verify_server(args.profile, profile.health_url)
        core_output = run_dir / ".core-results.json"
        raw_rows = run_locked_workload(
            root / profile.workload,
            core_output,
            profile.workload_sha256,
            root=root,
        )
        core_output.unlink(missing_ok=True)

        if profile.supplemental_workload is not None:
            supplemental_output = run_dir / ".supplemental-results.json"
            supplemental_rows = run_locked_workload(
                root / profile.supplemental_workload,
                supplemental_output,
                profile.supplemental_workload_sha256 or "",
                root=root,
            )
            supplemental_output.unlink(missing_ok=True)

        evaluation = evaluate(
            raw_rows,
            profile.reference,
            profile.tolerance,
            profile.cv_limit,
        )
        status = (
            evaluation.status
            if host_report.strict_ok
            else "COMPATIBILITY_RUN"
        )
        write_run_artifacts(
            run_dir=run_dir,
            lock_path=lock_path,
            release=release,
            profile=args.profile,
            host_report=host_report,
            raw_rows=raw_rows,
            supplemental_rows=supplemental_rows,
            evaluation=evaluation,
            status=status,
        )
        return _exit_code(status)
    except Exception as error:
        write_run_artifacts(
            run_dir=run_dir,
            lock_path=lock_path,
            release=release,
            profile=args.profile,
            host_report=host_report,
            raw_rows=raw_rows,
            supplemental_rows=supplemental_rows,
            evaluation=evaluation,
            status="NOT_REPRODUCED",
            error=str(error),
        )
        print(f"reproduction failed: {error}", file=sys.stderr)
        return 1
    finally:
        if runtime_attempted:
            stop(compose_file, project, env)


def run_benchmark(
    args: argparse.Namespace,
    *,
    root: Path = REPO_ROOT,
) -> int:
    release = resolve_release(args.release, root=root)
    lock_path = _release_lock_path(root, release)
    release_lock = load_lock(lock_path)
    profile = release_lock.profiles[args.profile]
    run_dir = _new_run_dir(args.runs_root, args.profile)
    rows = run_locked_workload(
        root / profile.workload,
        run_dir / ".core-results.json",
        profile.workload_sha256,
        root=root,
    )
    evaluation = evaluate(
        rows,
        profile.reference,
        profile.tolerance,
        profile.cv_limit,
    )
    write_run_artifacts(
        run_dir=run_dir,
        lock_path=lock_path,
        release=release,
        profile=args.profile,
        host_report={"strict_ok": None, "note": "host probe not rerun"},
        raw_rows=rows,
        supplemental_rows=None,
        evaluation=evaluation,
        status=evaluation.status,
    )
    return _exit_code(evaluation.status)


def run_verify(
    args: argparse.Namespace,
    *,
    root: Path = REPO_ROOT,
) -> int:
    del root
    result_dir: Path = args.result_dir
    release_lock = load_lock(result_dir / "release-lock.yaml")
    summary_path = result_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    profile_name = str(summary["profile"])
    profile = release_lock.profiles[profile_name]
    raw = json.loads(
        (result_dir / "raw-results.json").read_text(encoding="utf-8")
    )
    rows = raw["core"] if isinstance(raw, dict) else raw
    evaluation = evaluate(
        rows,
        profile.reference,
        profile.tolerance,
        profile.cv_limit,
    )
    compatibility = summary.get("status") == "COMPATIBILITY_RUN"
    environment_path = result_dir / "environment.json"
    if environment_path.is_file():
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        host = environment.get("host", {}) if isinstance(environment, dict) else {}
        if isinstance(host, dict) and host.get("strict_ok") is False:
            compatibility = True
    summary["status"] = (
        "COMPATIBILITY_RUN" if compatibility else evaluation.status
    )
    summary["evaluation"] = evaluation.to_dict()
    if not compatibility:
        summary["error"] = None
    write_json(summary_path, summary)
    return _exit_code(str(summary["status"]))


def run_check_host(
    args: argparse.Namespace,
    *,
    root: Path = REPO_ROOT,
) -> int:
    release = resolve_release(args.release, root=root)
    release_lock = load_lock(_release_lock_path(root, release))
    report = probe_host(release_lock.hardware, args.model_root)
    print(json.dumps(redact_tree(_as_public_dict(report)), indent=2))
    return 0 if report.strict_ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "reproduce":
            return run_reproduce(args)
        if args.command == "benchmark":
            return run_benchmark(args)
        if args.command == "verify":
            return run_verify(args)
        if args.command == "check-host":
            return run_check_host(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"qwen36-repro: {error}", file=sys.stderr)
        return 1
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
