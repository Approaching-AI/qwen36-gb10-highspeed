#!/usr/bin/env python3
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

import yaml

from qwen36_repro.metrics import summarize_candidate
from qwen36_repro.report import redact, write_json


COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
CANDIDATE_RE = re.compile(
    r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}$"
)
ALLOWLIST = (
    "candidate.json",
    "model-manifests/main.yaml",
    "model-manifests/draft.yaml",
    "cache-on/environment.json",
    "cache-on/server-state.json",
    "cache-on/raw-results.json",
    "cache-on/cache-hit-raw.json",
    "cache-on/summary.json",
    "cache-off/environment.json",
    "cache-off/server-state.json",
    "cache-off/raw-results.json",
    "cache-off/summary.json",
)


class MaterializationError(ValueError):
    pass


def _safe_file(root: Path, relative: str) -> Path:
    parsed = PurePosixPath(relative)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise MaterializationError(
            f"unsafe evidence path: {relative}"
        )
    path = root.joinpath(*parsed.parts)
    if path.is_symlink():
        raise MaterializationError(
            f"evidence source is a symlink: {relative}"
        )
    try:
        path.resolve(strict=True).relative_to(root)
    except (FileNotFoundError, ValueError) as error:
        raise MaterializationError(
            f"evidence source is missing or unsafe: {relative}"
        ) from error
    if not path.is_file():
        raise MaterializationError(
            f"evidence source is not a file: {relative}"
        )
    return path


def _read_json(path: Path, label: str) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as error:
        raise MaterializationError(
            f"unable to read {label}"
        ) from error


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path, profile: str) -> list[dict[str, float]]:
    value = _read_json(path, f"{profile} raw results")
    if not isinstance(value, list) or not value:
        raise MaterializationError(
            f"{profile} raw results must be a non-empty list"
        )
    rows = [dict(item) for item in value if isinstance(item, dict)]
    try:
        rounds = {int(item["round"]) for item in rows}
    except (KeyError, TypeError, ValueError) as error:
        raise MaterializationError(
            f"{profile} raw results have invalid rounds"
        ) from error
    if len(rows) != len(value) or rounds != {1, 2, 3}:
        raise MaterializationError(
            f"{profile} requires exactly rounds 1, 2, and 3"
        )
    return rows  # type: ignore[return-value]


def _validated_candidate(root: Path) -> dict[str, object]:
    value = _read_json(
        _safe_file(root, "candidate.json"),
        "candidate",
    )
    if not isinstance(value, dict):
        raise MaterializationError(
            "candidate must be a JSON object"
        )
    candidate = {str(key): item for key, item in value.items()}
    image = candidate.get("image")
    hardware = candidate.get("hardware")
    profiles = candidate.get("profiles")
    if (
        candidate.get("schema_version") != 1
        or candidate.get("status")
        != "PRIVATE_REFERENCE_VALIDATED"
        or candidate.get("repository")
        != "Approaching-AI/qwen36-gb10-highspeed"
        or candidate.get("public_release") is not False
        or not CANDIDATE_RE.fullmatch(
            str(candidate.get("candidate_id", ""))
        )
        or not COMMIT_RE.fullmatch(
            str(candidate.get("git_commit", ""))
        )
        or candidate.get("git_branch") != "main"
        or not isinstance(image, dict)
        or not IMAGE_ID_RE.fullmatch(
            str(image.get("image_id", ""))
        )
        or not isinstance(hardware, dict)
        or not SHA256_RE.fullmatch(
            str(hardware.get("device_identity_salt", ""))
        )
        or not isinstance(profiles, list)
    ):
        raise MaterializationError(
            "candidate is not validated or has invalid provenance"
        )
    profile_names = [
        item.get("profile")
        for item in profiles
        if isinstance(item, dict)
    ]
    if profile_names != ["cache-on", "cache-off"] or any(
        not isinstance(item, dict)
        or item.get("status") != "PRIVATE_REFERENCE_VALIDATED"
        for item in profiles
    ):
        raise MaterializationError(
            "candidate must contain validated cache-on then cache-off"
        )
    return candidate


def _verify_model_manifests(
    root: Path,
    candidate: dict[str, object],
) -> None:
    expected = candidate.get("model_manifest_sha256")
    if not isinstance(expected, dict) or set(expected) != {
        "main",
        "draft",
    }:
        raise MaterializationError(
            "candidate model manifest hashes are incomplete"
        )
    for model in ("main", "draft"):
        path = _safe_file(
            root,
            f"model-manifests/{model}.yaml",
        )
        actual = _sha256_file(path)
        if not SHA256_RE.fullmatch(str(expected[model])) or (
            actual != expected[model]
        ):
            raise MaterializationError(
                f"model manifest hash mismatch: {model}"
            )


def _verify_profiles(root: Path) -> dict[str, object]:
    evaluations: dict[str, object] = {}
    commitments: list[str] = []
    for profile in ("cache-on", "cache-off"):
        summary = _read_json(
            _safe_file(root, f"{profile}/summary.json"),
            f"{profile} summary",
        )
        environment = _read_json(
            _safe_file(root, f"{profile}/environment.json"),
            f"{profile} environment",
        )
        if (
            not isinstance(summary, dict)
            or summary.get("profile") != profile
            or summary.get("status")
            != "PRIVATE_REFERENCE_VALIDATED"
            or not isinstance(environment, dict)
            or environment.get("strict_ok") is not True
            or environment.get("issues") not in ([], ())
        ):
            raise MaterializationError(
                f"{profile} is not a strict validated run"
            )
        commitment = str(
            environment.get(
                "device_identity_commitment_sha256",
                "",
            )
        )
        if not SHA256_RE.fullmatch(commitment):
            raise MaterializationError(
                f"{profile} has no valid device identity commitment"
            )
        commitments.append(commitment)

        rows = _rows(
            _safe_file(root, f"{profile}/raw-results.json"),
            profile,
        )
        evaluation = summarize_candidate(rows, cv_limit=0.03)
        if evaluation.status != "PRIVATE_REFERENCE_VALIDATED":
            raise MaterializationError(
                f"{profile} no longer passes recomputation"
            )
        evaluations[profile] = evaluation.to_dict()
    if len(set(commitments)) != 1:
        raise MaterializationError(
            "profile runs came from different device commitments"
        )
    _rows(
        _safe_file(root, "cache-on/cache-hit-raw.json"),
        "cache-on-hit",
    )
    return evaluations


def _copy_allowlisted(
    root: Path,
    output: Path,
) -> list[Path]:
    copied: list[Path] = []
    for relative in ALLOWLIST:
        source = _safe_file(root, relative)
        destination = output.joinpath(
            *PurePosixPath(relative).parts
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".json":
            write_json(
                destination,
                _read_json(source, relative),
            )
        elif source.suffix in {".yaml", ".yml"}:
            try:
                value = yaml.safe_load(
                    source.read_text(encoding="utf-8")
                )
            except (OSError, yaml.YAMLError) as error:
                raise MaterializationError(
                    f"unable to read {relative}"
                ) from error
            destination.write_text(
                yaml.safe_dump(
                    value,
                    sort_keys=False,
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )
        else:
            destination.write_text(
                redact(source.read_text(encoding="utf-8")),
                encoding="utf-8",
            )
        copied.append(destination)
    return copied


def _write_report(
    output: Path,
    candidate: dict[str, object],
    evaluations: dict[str, object],
) -> Path:
    image = candidate["image"]
    assert isinstance(image, dict)
    lines = [
        "# Private GB10 reference candidate",
        "",
        f"- Candidate: `{candidate['candidate_id']}`",
        "- Status: `PRIVATE_REFERENCE_VALIDATED`",
        "- Public release: `false`",
        f"- Image ID: `{image['image_id']}`",
    ]
    for profile in ("cache-on", "cache-off"):
        evaluation = evaluations[profile]
        assert isinstance(evaluation, dict)
        lines.extend(
            [
                "",
                f"## {profile}",
                "- medians: `"
                + json.dumps(
                    evaluation["medians"],
                    sort_keys=True,
                )
                + "`",
                "- cv: `"
                + json.dumps(
                    evaluation["cv"],
                    sort_keys=True,
                )
                + "`",
            ]
        )
    report = output / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def materialize(run_root: Path, output: Path) -> None:
    run_root = run_root.resolve(strict=True)
    output = output.resolve()
    if output.exists():
        raise MaterializationError(
            f"output already exists: {output}"
        )
    candidate = _validated_candidate(run_root)
    _verify_model_manifests(run_root, candidate)
    evaluations = _verify_profiles(run_root)

    output.mkdir(parents=True, exist_ok=False)
    copied = _copy_allowlisted(run_root, output)
    copied.append(_write_report(output, candidate, evaluations))
    checksum_lines = [
        f"{_sha256_file(path)}  "
        f"{path.relative_to(output).as_posix()}"
        for path in sorted(copied)
    ]
    (output / "checksums.txt").write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("scan_public_tree.py")),
            "--root",
            str(output),
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        materialize(args.run, args.output)
    except (
        OSError,
        ValueError,
        subprocess.SubprocessError,
    ) as error:
        print(
            "private evidence materialization failed: "
            + redact(str(error)),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
