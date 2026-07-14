from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import secrets
import subprocess
import sys

from .cli import run_locked_workload
from .host import probe_host
from .local_image import build_local_image
from .metrics import summarize_candidate
from .private_config import load_private_config
from .report import redact_tree, write_json
from .runtime import runtime_environment, start, stop
from .server_state import verify_server


REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATHS = {
    "cache-on": (
        "profiles/cache-on/compose.yaml",
        "benchmark/workloads/cache-on.yaml",
        "benchmark/workloads/cache-on-hit.yaml",
    ),
    "cache-off": (
        "profiles/cache-off/compose.yaml",
        "benchmark/workloads/cache-off.yaml",
        None,
    ),
}
EXPECTED_ORIGINS = {
    "git@github.com:Approaching-AI/qwen36-gb10-highspeed.git",
    "https://github.com/Approaching-AI/qwen36-gb10-highspeed.git",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="validate-private.sh")
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path(".data/private-runs"),
    )
    parser.add_argument(
        "--profiles",
        choices=("all", "cache-on", "cache-off"),
        default="all",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("private-validation.yaml"),
    )
    return parser


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)
    return digest.hexdigest()


def repository_state(root: Path) -> tuple[str, str]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    if dirty:
        raise RuntimeError(
            "private validation requires a clean worktree"
        )
    if branch != "main":
        raise RuntimeError(
            f"private validation requires main, found {branch!r}"
        )
    origin = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    if origin not in EXPECTED_ORIGINS:
        raise RuntimeError(
            f"unexpected origin repository: {origin!r}"
        )
    return commit, branch


def generate_model_manifests(
    root: Path,
    model_root: Path,
    output: Path,
    main_directory: str,
    draft_directory: str,
) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    for model, directory in (
        ("main", main_directory),
        ("draft", draft_directory),
    ):
        destination = output / f"{model}.yaml"
        subprocess.run(
            [
                sys.executable,
                str(root / "tools/make_model_manifest.py"),
                str(model_root / directory),
                "--model",
                model,
                "--directory",
                directory,
                "--output",
                str(destination),
            ],
            cwd=root,
            check=True,
        )
        result[model] = file_sha256(destination)
    return result


def assert_manifest_set_equal(
    before: dict[str, str],
    after: dict[str, str],
) -> None:
    if before != after:
        raise RuntimeError(
            f"model manifest changed: before={before}, after={after}"
        )


def _public(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return redact_tree(asdict(value))
    if hasattr(value, "__dict__"):
        return redact_tree(vars(value))
    return redact_tree(value)


def run_workload(
    profile: str,
    supplemental: bool,
    run_dir: Path,
    *,
    root: Path = REPO_ROOT,
) -> list[dict[str, float]]:
    _compose, core, extra = PROFILE_PATHS[profile]
    relative = extra if supplemental else core
    if relative is None:
        raise ValueError(
            f"{profile} has no supplemental workload"
        )
    workload = root / relative
    output = run_dir / (
        "cache-hit-raw.json"
        if supplemental
        else "raw-results.json"
    )
    return run_locked_workload(
        workload,
        output,
        file_sha256(workload),
        root=root,
    )


def _run_profile(
    profile: str,
    image_ref: str,
    model_root: Path,
    main_directory: str,
    draft_directory: str,
    run_dir: Path,
    host_report: object,
    *,
    root: Path = REPO_ROOT,
) -> dict[str, object]:
    compose_relative, _core, supplemental = PROFILE_PATHS[profile]
    compose = root / compose_relative
    env = runtime_environment(
        image_ref,
        model_root / main_directory,
        model_root / draft_directory,
        run_dir,
    )
    project = (
        f"qwen36-private-{profile}-{run_dir.parent.name[-12:]}"
    )
    started = False
    try:
        started = True
        start(
            compose,
            project,
            env,
            "http://127.0.0.1:30000/health",
        )
        server_state = verify_server(
            profile,
            "http://127.0.0.1:30000/health",
        )
        rows = run_workload(
            profile,
            False,
            run_dir,
            root=root,
        )
        evaluation = summarize_candidate(rows, cv_limit=0.03)
        supplemental_rows = (
            run_workload(
                profile,
                True,
                run_dir,
                root=root,
            )
            if supplemental is not None
            else None
        )
        supplemental_evaluation = (
            summarize_candidate(
                supplemental_rows,
                cv_limit=0.03,
            ).to_dict()
            if supplemental_rows is not None
            else None
        )
        write_json(
            run_dir / "environment.json",
            _public(host_report),
        )
        write_json(
            run_dir / "server-state.json",
            server_state,
        )
        write_json(
            run_dir / "summary.json",
            {
                "profile": profile,
                "status": evaluation.status,
                "evaluation": evaluation.to_dict(),
                "supplemental_evaluation": supplemental_evaluation,
                "supplemental_result_file": (
                    "cache-hit-raw.json"
                    if supplemental_rows is not None
                    else None
                ),
            },
        )
        return {
            "profile": profile,
            "status": evaluation.status,
            "evaluation": evaluation.to_dict(),
            "supplemental_evaluation": supplemental_evaluation,
        }
    finally:
        if started:
            stop(compose, project, env)


def run_private_validation(
    args: argparse.Namespace,
    *,
    root: Path = REPO_ROOT,
) -> int:
    root = root.resolve(strict=True)
    config_path = (
        args.config
        if args.config.is_absolute()
        else root / args.config
    )
    config = load_private_config(config_path)
    commit, branch = repository_state(root)
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + commit[:12]
    )
    runs_root = (
        args.runs_root
        if args.runs_root.is_absolute()
        else root / args.runs_root
    )
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    salt = secrets.token_hex(32)
    hardware = config.hardware_spec(salt)
    initial_host = probe_host(hardware, args.model_root)
    write_json(
        run_dir / "preflight.json",
        _public(initial_host),
    )
    if not initial_host.strict_ok:
        write_json(
            run_dir / "candidate.json",
            {
                "status": "COMPATIBILITY_RUN",
                "issues": list(initial_host.issues),
            },
        )
        return 1

    before = generate_model_manifests(
        root,
        args.model_root,
        run_dir / "model-manifests-before",
        config.main_directory,
        config.draft_directory,
    )
    image = build_local_image(root, config, commit)
    after = generate_model_manifests(
        root,
        args.model_root,
        run_dir / "model-manifests",
        config.main_directory,
        config.draft_directory,
    )
    assert_manifest_set_equal(before, after)
    selected = (
        config.profiles
        if args.profiles == "all"
        else (args.profiles,)
    )
    profile_results: list[dict[str, object]] = []
    for profile in selected:
        host = probe_host(hardware, args.model_root)
        if not host.strict_ok:
            raise RuntimeError(
                f"strict host check failed before {profile}: "
                f"{host.issues}"
            )
        profile_results.append(
            _run_profile(
                profile,
                image.ref,
                args.model_root,
                config.main_directory,
                config.draft_directory,
                run_dir / profile,
                host,
                root=root,
            )
        )
        after_stop = probe_host(hardware, args.model_root)
        if not after_stop.strict_ok:
            raise RuntimeError(
                f"strict host check failed after {profile}: "
                f"{after_stop.issues}"
            )

    status = (
        "PRIVATE_REFERENCE_VALIDATED"
        if len(profile_results) == 2
        and all(
            item["status"] == "PRIVATE_REFERENCE_VALIDATED"
            for item in profile_results
        )
        else "INVALID_RUN"
    )
    candidate = {
        "schema_version": 1,
        "candidate_id": run_id,
        "status": status,
        "repository": config.repository,
        "git_commit": commit,
        "git_branch": branch,
        "image": {
            "ref": image.ref,
            "image_id": image.image_id,
            "labels": image.labels,
        },
        "hardware": {"device_identity_salt": salt},
        "model_manifest_sha256": after,
        "profiles": profile_results,
        "public_release": False,
    }
    write_json(run_dir / "candidate.json", candidate)
    runs_root.mkdir(parents=True, exist_ok=True)
    (runs_root / "LATEST").write_text(
        str(run_dir.resolve()) + "\n",
        encoding="utf-8",
    )
    print(run_dir)
    return 0 if status == "PRIVATE_REFERENCE_VALIDATED" else 2


def main() -> int:
    try:
        return run_private_validation(build_parser().parse_args())
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        print(
            f"private validation failed: {redact_tree(str(error))}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
