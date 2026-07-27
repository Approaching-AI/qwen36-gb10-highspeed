from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from typing import Callable

import pytest
import yaml

from qwen36_repro.cli import write_run_artifacts


def load_tool(name: str):
    path = Path("tools") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tool = load_tool("prepare_certification_evidence")


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _write_yaml(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(value, sort_keys=False),
        encoding="utf-8",
    )


@dataclass(frozen=True)
class EvidenceFixture:
    root: Path
    candidate_lock: Path
    cache_on_run: Path
    cache_off_run: Path
    output: Path
    fingerprint: str
    commitment: str
    image_ref: str


def _candidate_lock(root: Path) -> dict[str, object]:
    immutable_sha = "a" * 64
    revision = "b" * 40
    image_ref = f"ghcr.io/acme/qwen36@sha256:{immutable_sha}"
    profiles: dict[str, dict[str, object]] = {}
    for name in ("cache-on", "cache-off"):
        profile_path = root / f"profiles/{name}/profile.yaml"
        compose_path = root / f"profiles/{name}/compose.yaml"
        workload_path = root / f"benchmark/workloads/{name}.yaml"
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        compose_path.parent.mkdir(parents=True, exist_ok=True)
        workload_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(
            f"schema_version: 1\nprofile: {name}\n",
            encoding="utf-8",
        )
        compose_path.write_text(
            f"services:\n  {name}: {{}}\n",
            encoding="utf-8",
        )
        workload_path.write_text(
            f"schema_version: 1\nprofile: {name}\n",
            encoding="utf-8",
        )
        profiles[name] = {
            "profile": profile_path.relative_to(root).as_posix(),
            "profile_sha256": _sha256(profile_path),
            "image": {
                "ref": image_ref,
                "cosign_identity": (
                    "https://github.com/acme/qwen36/.github/workflows/"
                    "candidate.yml@refs/heads/main"
                ),
                "oidc_issuer": "https://token.actions.githubusercontent.com",
            },
            "compose_file": compose_path.relative_to(root).as_posix(),
            "compose_sha256": _sha256(compose_path),
            "health_url": "http://127.0.0.1:30000/health",
            "workload": workload_path.relative_to(root).as_posix(),
            "workload_sha256": _sha256(workload_path),
            "reference": {
                "ttft_ms": 100.0,
                "prefill_tps": 200.0,
                "decode_tps": 50.0,
            },
            "tolerance": 0.05,
            "cv_limit": 0.03,
        }
    supplemental = root / "benchmark/workloads/cache-on-hit.yaml"
    supplemental.write_text(
        "schema_version: 1\nprofile: cache-on-hit\n",
        encoding="utf-8",
    )
    profiles["cache-on"]["supplemental_workload"] = (
        supplemental.relative_to(root).as_posix()
    )
    profiles["cache-on"]["supplemental_workload_sha256"] = _sha256(
        supplemental
    )
    return {
        "schema_version": 1,
        "release": "v1.0.0",
        "release_state": "candidate",
        "provenance": {
            "git_commit": revision,
            "integrity": {
                "files": [
                    {
                        "path": "benchmark/runner/client.py",
                        "sha256": immutable_sha,
                    }
                ]
            },
        },
        "hardware": {
            "os": "linux",
            "architecture": "arm64",
            "accelerator_pattern": r"(?:NVIDIA GB10|DGX Spark)",
            "driver_pattern": r"580\.00",
            "kernel_pattern": r"6\.8\.0",
            "minimum_free_bytes": 160_000_000_000,
            "cuda_version_pattern": r"13\.0",
            "firmware_pattern": r"96\.10\.00\.00\.01",
            "minimum_memory_mib": 120000,
            "minimum_available_memory_bytes": 80_000_000_000,
            "maximum_temperature_c": 80,
            "require_nvidia_container_runtime": True,
            "power_supply_requirement": "NVIDIA supplied 240W adapter",
            "device_identity_salt": "c" * 64,
        },
        "models": {
            key: {
                "directory": directory,
                "sources": {
                    "huggingface": {"repo": repo, "revision": revision},
                    "modelscope": {"repo": repo, "revision": revision},
                },
                "files": [
                    {
                        "path": "config.json",
                        "size": 3,
                        "sha256": immutable_sha,
                    }
                ],
            }
            for key, directory, repo in (
                ("main", "Qwen3.6-35B-A3B", "Qwen/Qwen3.6-35B-A3B"),
                (
                    "draft",
                    "Qwen3.6-35B-A3B-DFlash",
                    "z-lab/Qwen3.6-35B-A3B-DFlash",
                ),
            )
        },
        "profiles": profiles,
    }


@pytest.fixture
def evidence_fixture(tmp_path: Path) -> EvidenceFixture:
    root = tmp_path / "repo"
    root.mkdir()
    raw_lock = _candidate_lock(root)
    candidate_lock = root / ".data/candidate/v1.0.0/release-lock.yaml"
    _write_yaml(candidate_lock, raw_lock)
    fingerprint = sha256(b"test15-hardware").hexdigest()
    commitment = sha256(b"test15-device").hexdigest()
    host = {
        "strict_ok": True,
        "issues": [],
        "hardware_fingerprint_sha256": fingerprint,
        "device_identity_commitment_sha256": commitment,
    }
    runs: dict[str, Path] = {}
    for name in ("cache-on", "cache-off"):
        run_dir = root / f".data/second/{name}"
        write_run_artifacts(
            run_dir=run_dir,
            lock_path=candidate_lock,
            release="v1.0.0",
            profile=name,
            host_report=host,
            raw_rows=[
                {
                    "round": round_number,
                    "ttft_ms": 100.0,
                    "prefill_tps": 200.0,
                    "decode_tps": 50.0,
                }
                for round_number in (1, 2, 3)
            ],
            supplemental_rows=None,
            evaluation=None,
            status="REPRODUCED",
        )
        runs[name] = run_dir
    return EvidenceFixture(
        root=root,
        candidate_lock=candidate_lock,
        cache_on_run=runs["cache-on"],
        cache_off_run=runs["cache-off"],
        output=root / ".data/second/test15.json",
        fingerprint=fingerprint,
        commitment=commitment,
        image_ref=str(
            raw_lock["profiles"]["cache-on"]["image"]["ref"]  # type: ignore[index]
        ),
    )


def _prepare(fixture: EvidenceFixture, **overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "repository_root": fixture.root,
        "candidate_lock": fixture.candidate_lock,
        "machine_id": "test15",
        "cache_on_run": fixture.cache_on_run,
        "cache_off_run": fixture.cache_off_run,
        "independent_physical_machine_attested": True,
        "output": fixture.output,
    }
    values.update(overrides)
    return tool.prepare_evidence(**values)


def _assert_rejected(
    fixture: EvidenceFixture,
    match: str,
    **overrides: object,
) -> None:
    with pytest.raises(tool.EvidenceError, match=match):
        _prepare(fixture, **overrides)
    assert not fixture.output.exists()


def _mutate_json(path: Path, mutation: Callable[[dict[str, object]], None]) -> None:
    value = _read_json(path)
    mutation(value)
    _write_json(path, value)


def test_prepare_evidence_writes_canonical_second_machine_document(
    evidence_fixture: EvidenceFixture,
) -> None:
    fixture = evidence_fixture
    raw_lock = yaml.safe_load(
        fixture.candidate_lock.read_text(encoding="utf-8")
    )

    result = tool.prepare_evidence(
        repository_root=fixture.root,
        candidate_lock=(
            fixture.root / ".data/candidate/v1.0.0/release-lock.yaml"
        ),
        machine_id="test15",
        cache_on_run=fixture.root / ".data/second/cache-on",
        cache_off_run=fixture.root / ".data/second/cache-off",
        independent_physical_machine_attested=True,
        output=fixture.root / ".data/second/test15.json",
    )

    expected_profiles = {}
    for name in ("cache-on", "cache-off"):
        locked = raw_lock["profiles"][name]
        expected_profiles[name] = {
            "status": "REPRODUCED",
            "raw_results": f".data/second/{name}/raw-results.json",
            "environment": f".data/second/{name}/environment.json",
            "profile_sha256": locked["profile_sha256"],
            "compose_sha256": locked["compose_sha256"],
            "workload_sha256": locked["workload_sha256"],
        }
    assert result == {
        "schema_version": 1,
        "machine_id": "test15",
        "release": "v1.0.0",
        "image_ref": fixture.image_ref,
        "hardware_fingerprint_sha256": fixture.fingerprint,
        "device_identity_commitment_sha256": fixture.commitment,
        "independent_physical_machine_attested": True,
        "profiles": expected_profiles,
    }
    assert _read_json(fixture.output) == result
    assert fixture.output.read_text(encoding="utf-8") == (
        json.dumps(result, sort_keys=True, indent=2) + "\n"
    )


def test_rejects_non_reproduced_summary(
    evidence_fixture: EvidenceFixture,
) -> None:
    _mutate_json(
        evidence_fixture.cache_on_run / "summary.json",
        lambda value: value.__setitem__("status", "NOT_REPRODUCED"),
    )
    _assert_rejected(evidence_fixture, "REPRODUCED")


@pytest.mark.parametrize(
    ("field", "value", "match"),
    (
        ("release", "v9.9.9", "summary.*release"),
        ("profile", "cache-off", "summary.*profile"),
    ),
)
def test_rejects_wrong_summary_identity(
    evidence_fixture: EvidenceFixture,
    field: str,
    value: str,
    match: str,
) -> None:
    _mutate_json(
        evidence_fixture.cache_on_run / "summary.json",
        lambda document: document.__setitem__(field, value),
    )
    _assert_rejected(evidence_fixture, match)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    (
        ("release", "v9.9.9", "environment.*release"),
        ("profile", "cache-off", "environment.*profile"),
    ),
)
def test_rejects_wrong_environment_identity(
    evidence_fixture: EvidenceFixture,
    field: str,
    value: str,
    match: str,
) -> None:
    _mutate_json(
        evidence_fixture.cache_on_run / "environment.json",
        lambda document: document.__setitem__(field, value),
    )
    _assert_rejected(evidence_fixture, match)


def test_rejects_non_candidate_lock(evidence_fixture: EvidenceFixture) -> None:
    raw_lock = yaml.safe_load(
        evidence_fixture.candidate_lock.read_text(encoding="utf-8")
    )
    raw_lock["release_state"] = "final"
    _write_yaml(evidence_fixture.candidate_lock, raw_lock)
    _assert_rejected(evidence_fixture, "release_state.*candidate")


@pytest.mark.parametrize("machine_id", ("", "../test15", "test 15", "x" * 129))
def test_rejects_invalid_machine_id(
    evidence_fixture: EvidenceFixture,
    machine_id: str,
) -> None:
    _assert_rejected(
        evidence_fixture,
        "machine_id",
        machine_id=machine_id,
    )


def test_rejects_false_physical_attestation(
    evidence_fixture: EvidenceFixture,
) -> None:
    _assert_rejected(
        evidence_fixture,
        "physical machine attestation",
        independent_physical_machine_attested=False,
    )


@pytest.mark.parametrize("change", ("bytes", "image"))
def test_rejects_run_lock_that_differs_from_candidate(
    evidence_fixture: EvidenceFixture,
    change: str,
) -> None:
    run_lock = evidence_fixture.cache_on_run / "release-lock.yaml"
    if change == "bytes":
        run_lock.write_bytes(run_lock.read_bytes() + b"\n")
    else:
        raw_lock = yaml.safe_load(run_lock.read_text(encoding="utf-8"))
        raw_lock["profiles"]["cache-on"]["image"]["ref"] = (
            "ghcr.io/acme/qwen36@sha256:" + "d" * 64
        )
        raw_lock["profiles"]["cache-off"]["image"]["ref"] = (
            "ghcr.io/acme/qwen36@sha256:" + "d" * 64
        )
        _write_yaml(run_lock, raw_lock)
    _assert_rejected(evidence_fixture, "release-lock.*candidate")


def test_rejects_candidate_profiles_with_different_images(
    evidence_fixture: EvidenceFixture,
) -> None:
    raw_lock = yaml.safe_load(
        evidence_fixture.candidate_lock.read_text(encoding="utf-8")
    )
    raw_lock["profiles"]["cache-off"]["image"]["ref"] = (
        "ghcr.io/acme/qwen36@sha256:" + "d" * 64
    )
    _write_yaml(evidence_fixture.candidate_lock, raw_lock)
    _assert_rejected(evidence_fixture, "common.*image")


@pytest.mark.parametrize(
    ("relative", "match"),
    (
        ("profiles/cache-on/profile.yaml", "profile.*changed"),
        ("profiles/cache-on/compose.yaml", "compose.*changed"),
        ("benchmark/workloads/cache-on.yaml", "workload.*changed"),
    ),
)
def test_rejects_checkout_drift_from_candidate_hashes(
    evidence_fixture: EvidenceFixture,
    relative: str,
    match: str,
) -> None:
    (evidence_fixture.root / relative).write_text(
        "changed: true\n",
        encoding="utf-8",
    )
    _assert_rejected(evidence_fixture, match)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    (
        ("strict_ok", False, "strict"),
        ("issues", ["temperature too high"], "issues"),
        ("hardware_fingerprint_sha256", "A" * 64, "fingerprint"),
        ("hardware_fingerprint_sha256", "a" * 63, "fingerprint"),
        ("device_identity_commitment_sha256", None, "commitment"),
        ("device_identity_commitment_sha256", "g" * 64, "commitment"),
    ),
)
def test_rejects_invalid_strict_host_evidence(
    evidence_fixture: EvidenceFixture,
    field: str,
    value: object,
    match: str,
) -> None:
    def mutate(document: dict[str, object]) -> None:
        host = document["host"]
        assert isinstance(host, dict)
        if value is None:
            host.pop(field)
        else:
            host[field] = value

    _mutate_json(
        evidence_fixture.cache_on_run / "environment.json",
        mutate,
    )
    _assert_rejected(evidence_fixture, match)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    (
        ("hardware_fingerprint_sha256", "d" * 64, "fingerprint.*match"),
        ("device_identity_commitment_sha256", "e" * 64, "commitment.*match"),
    ),
)
def test_rejects_different_host_identity_between_profiles(
    evidence_fixture: EvidenceFixture,
    field: str,
    value: str,
    match: str,
) -> None:
    def mutate(document: dict[str, object]) -> None:
        host = document["host"]
        assert isinstance(host, dict)
        host[field] = value

    _mutate_json(
        evidence_fixture.cache_off_run / "environment.json",
        mutate,
    )
    _assert_rejected(evidence_fixture, match)


@pytest.mark.parametrize("core", (None, [], {}, "rows"))
def test_rejects_missing_or_invalid_raw_results_core(
    evidence_fixture: EvidenceFixture,
    core: object,
) -> None:
    path = evidence_fixture.cache_on_run / "raw-results.json"
    if core is None:
        _write_json(path, {"supplemental": None})
    else:
        _write_json(path, {"core": core})
    _assert_rejected(evidence_fixture, "core.*non-empty list")


@pytest.mark.parametrize("unsafe", ("candidate", "run", "output"))
def test_rejects_paths_outside_repository(
    evidence_fixture: EvidenceFixture,
    tmp_path: Path,
    unsafe: str,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    overrides: dict[str, object] = {}
    if unsafe == "candidate":
        candidate = outside / "release-lock.yaml"
        shutil.copyfile(evidence_fixture.candidate_lock, candidate)
        overrides["candidate_lock"] = candidate
    elif unsafe == "run":
        run = outside / "cache-on"
        shutil.copytree(evidence_fixture.cache_on_run, run)
        overrides["cache_on_run"] = run
    else:
        overrides["output"] = outside / "test15.json"
    _assert_rejected(evidence_fixture, "inside repository", **overrides)


def test_rejects_run_directory_symlink_that_escapes_repository(
    evidence_fixture: EvidenceFixture,
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside-run"
    shutil.copytree(evidence_fixture.cache_on_run, outside)
    link = evidence_fixture.root / ".data/second/cache-on-link"
    link.symlink_to(outside, target_is_directory=True)
    _assert_rejected(
        evidence_fixture,
        "inside repository",
        cache_on_run=link,
    )


def test_rejects_explicit_path_traversal_inside_repository(
    evidence_fixture: EvidenceFixture,
) -> None:
    traversing_run = (
        evidence_fixture.root
        / ".data/second/../second/cache-on"
    )
    _assert_rejected(
        evidence_fixture,
        "inside repository",
        cache_on_run=traversing_run,
    )


def test_rejects_unsafe_control_characters_in_emitted_paths(
    evidence_fixture: EvidenceFixture,
) -> None:
    unsafe_run = evidence_fixture.root / ".data/second/cache-on\nunsafe"
    shutil.copytree(evidence_fixture.cache_on_run, unsafe_run)
    _assert_rejected(
        evidence_fixture,
        "safe repository-relative",
        cache_on_run=unsafe_run,
    )


def test_rejects_dangling_output_symlink_without_replacing_it(
    evidence_fixture: EvidenceFixture,
    tmp_path: Path,
) -> None:
    evidence_fixture.output.symlink_to(tmp_path / "missing-output")

    with pytest.raises(tool.EvidenceError, match="regular file"):
        _prepare(evidence_fixture)

    assert evidence_fixture.output.is_symlink()


@pytest.mark.parametrize(
    "filename",
    ("summary.json", "environment.json", "raw-results.json", "release-lock.yaml"),
)
def test_rejects_missing_fixed_run_artifact(
    evidence_fixture: EvidenceFixture,
    filename: str,
) -> None:
    (evidence_fixture.cache_on_run / filename).unlink()
    _assert_rejected(evidence_fixture, filename)


@pytest.mark.parametrize("invalid", ("malformed", "mutable-image"))
def test_rejects_structurally_invalid_candidate_lock(
    evidence_fixture: EvidenceFixture,
    invalid: str,
) -> None:
    if invalid == "malformed":
        evidence_fixture.candidate_lock.write_text(
            "profiles: [not: valid",
            encoding="utf-8",
        )
    else:
        raw_lock = yaml.safe_load(
            evidence_fixture.candidate_lock.read_text(encoding="utf-8")
        )
        for profile in ("cache-on", "cache-off"):
            raw_lock["profiles"][profile]["image"]["ref"] = (
                "ghcr.io/acme/qwen36:latest"
            )
        _write_yaml(evidence_fixture.candidate_lock, raw_lock)
    _assert_rejected(evidence_fixture, "candidate lock is invalid")


def test_validation_failure_preserves_existing_output(
    evidence_fixture: EvidenceFixture,
) -> None:
    original = b"existing certification evidence\n"
    evidence_fixture.output.write_bytes(original)
    _mutate_json(
        evidence_fixture.cache_off_run / "summary.json",
        lambda value: value.__setitem__("status", "NOT_REPRODUCED"),
    )

    with pytest.raises(tool.EvidenceError, match="REPRODUCED"):
        _prepare(evidence_fixture)

    assert evidence_fixture.output.read_bytes() == original


def test_cli_parse_error_does_not_leak_artifact_contents(
    evidence_fixture: EvidenceFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_marker = "SUPER_SECRET_ARTIFACT_MARKER"
    (evidence_fixture.cache_on_run / "summary.json").write_text(
        secret_marker,
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as raised:
        tool.main(
            [
                "--repository-root",
                str(evidence_fixture.root),
                "--candidate-lock",
                str(evidence_fixture.candidate_lock),
                "--machine-id",
                "test15",
                "--cache-on-run",
                str(evidence_fixture.cache_on_run),
                "--cache-off-run",
                str(evidence_fixture.cache_off_run),
                "--independent-physical-machine-attested",
                "--output",
                str(evidence_fixture.output),
            ]
        )

    captured = capsys.readouterr()
    assert raised.value.code == 2
    assert captured.out == ""
    assert secret_marker not in captured.err
    assert not evidence_fixture.output.exists()


@pytest.mark.parametrize(
    "protected_file",
    (
        "candidate",
        "cache-on-environment",
        "cache-off-raw-results",
        "cache-on-profile",
    ),
)
def test_rejects_output_that_is_a_protected_input(
    evidence_fixture: EvidenceFixture,
    protected_file: str,
) -> None:
    paths = {
        "candidate": evidence_fixture.candidate_lock,
        "cache-on-environment": (
            evidence_fixture.cache_on_run / "environment.json"
        ),
        "cache-off-raw-results": (
            evidence_fixture.cache_off_run / "raw-results.json"
        ),
        "cache-on-profile": (
            evidence_fixture.root / "profiles/cache-on/profile.yaml"
        ),
    }
    protected_path = paths[protected_file]
    original = protected_path.read_bytes()

    with pytest.raises(tool.EvidenceError, match="protected input"):
        _prepare(evidence_fixture, output=protected_path)

    assert protected_path.read_bytes() == original


def test_rejects_output_symlink_alias_to_protected_input(
    evidence_fixture: EvidenceFixture,
) -> None:
    protected_path = (
        evidence_fixture.cache_on_run / "environment.json"
    )
    original = protected_path.read_bytes()
    alias = evidence_fixture.root / ".data/second/protected-alias.json"
    alias.symlink_to(protected_path)

    with pytest.raises(tool.EvidenceError, match="protected input"):
        _prepare(evidence_fixture, output=alias)

    assert alias.is_symlink()
    assert protected_path.read_bytes() == original


def test_rejects_case_variant_output_alias_to_protected_input(
    evidence_fixture: EvidenceFixture,
) -> None:
    protected_path = (
        evidence_fixture.cache_on_run / "environment.json"
    )
    alias = protected_path.with_name(protected_path.name.upper())
    if not alias.exists():
        pytest.skip("filesystem is case-sensitive")
    assert alias != protected_path
    original = protected_path.read_bytes()

    with pytest.raises(tool.EvidenceError, match="protected input"):
        _prepare(evidence_fixture, output=alias)

    assert protected_path.read_bytes() == original
