from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import pytest


def load_materializer():
    path = Path("tools/materialize_private_validation.py")
    assert path.is_file(), "private validation materializer is missing"
    spec = importlib.util.spec_from_file_location(
        "materialize_private_validation",
        path,
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_valid_run(root: Path) -> None:
    manifests = root / "model-manifests"
    manifests.mkdir(parents=True)
    for name in ("main", "draft"):
        (manifests / f"{name}.yaml").write_text(
            "schema_version: 1\n"
            f"model: {name}\n"
            "directory: Model\n"
            "files:\n"
            "  - path: config.json\n"
            "    size: 2\n"
            f"    sha256: {'a' * 64}\n",
            encoding="utf-8",
        )

    profiles = []
    for name in ("cache-on", "cache-off"):
        directory = root / name
        directory.mkdir()
        rows = stable_rows()
        (directory / "raw-results.json").write_text(
            json.dumps(rows),
            encoding="utf-8",
        )
        (directory / "summary.json").write_text(
            json.dumps(
                {
                    "profile": name,
                    "status": "PRIVATE_REFERENCE_VALIDATED",
                }
            ),
            encoding="utf-8",
        )
        (directory / "environment.json").write_text(
            json.dumps(
                {
                    "strict_ok": True,
                    "issues": [],
                    "device_identity_commitment_sha256": "e" * 64,
                    "note": (
                        "model at /"
                        + "home/private/models via 192"
                        + ".168.1.2"
                    ),
                }
            ),
            encoding="utf-8",
        )
        (directory / "server-state.json").write_text(
            "{}\n",
            encoding="utf-8",
        )
        if name == "cache-on":
            (directory / "cache-hit-raw.json").write_text(
                json.dumps(rows),
                encoding="utf-8",
            )
        profiles.append(
            {
                "profile": name,
                "status": "PRIVATE_REFERENCE_VALIDATED",
            }
        )

    (root / "candidate.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "candidate_id": "20260714T120000Z-" + "b" * 12,
                "status": "PRIVATE_REFERENCE_VALIDATED",
                "repository": (
                    "Approaching-AI/qwen36-gb10-highspeed"
                ),
                "git_commit": "b" * 40,
                "git_branch": "main",
                "image": {
                    "image_id": "sha256:" + "c" * 64,
                },
                "hardware": {
                    "device_identity_salt": "d" * 64,
                },
                "model_manifest_sha256": {
                    "main": file_sha256(manifests / "main.yaml"),
                    "draft": file_sha256(manifests / "draft.yaml"),
                },
                "profiles": profiles,
                "public_release": False,
            }
        ),
        encoding="utf-8",
    )


def test_materialize_copies_only_allowlisted_redacted_evidence(
    tmp_path: Path,
) -> None:
    tool = load_materializer()
    run = tmp_path / "run"
    run.mkdir()
    write_valid_run(run)
    (run / "server.log").write_text(
        "must stay local\n",
        encoding="utf-8",
    )
    output = tmp_path / "public"

    tool.materialize(run, output)

    assert (output / "candidate.json").is_file()
    assert not (output / "server.log").exists()
    assert (output / "checksums.txt").is_file()
    assert (output / "report.md").is_file()
    environment = (output / "cache-on/environment.json").read_text(
        encoding="utf-8"
    )
    assert "[REDACTED_HOME]" in environment
    assert "[REDACTED_IP]" in environment
    assert "private/models" not in environment


def test_materialize_rejects_non_strict_candidate(
    tmp_path: Path,
) -> None:
    tool = load_materializer()
    run = tmp_path / "run"
    run.mkdir()
    write_valid_run(run)
    candidate_path = run / "candidate.json"
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    candidate["status"] = "INVALID_RUN"
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")

    with pytest.raises(tool.MaterializationError, match="not validated"):
        tool.materialize(run, tmp_path / "public")


def test_materialize_rejects_model_manifest_hash_mismatch(
    tmp_path: Path,
) -> None:
    tool = load_materializer()
    run = tmp_path / "run"
    run.mkdir()
    write_valid_run(run)
    (run / "model-manifests/main.yaml").write_text(
        "changed\n",
        encoding="utf-8",
    )

    with pytest.raises(tool.MaterializationError, match="manifest hash"):
        tool.materialize(run, tmp_path / "public")


def test_materialize_rejects_symlinked_allowlist_source(
    tmp_path: Path,
) -> None:
    tool = load_materializer()
    run = tmp_path / "run"
    run.mkdir()
    write_valid_run(run)
    state = run / "cache-off/server-state.json"
    state.unlink()
    state.symlink_to(run / "cache-on/server-state.json")

    with pytest.raises(tool.MaterializationError, match="symlink"):
        tool.materialize(run, tmp_path / "public")
