from __future__ import annotations

from dataclasses import dataclass
import errno
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Callable

import pytest
import yaml

import qwen36_repro.certification_io as certification_io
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
materializer = load_tool("materialize_release")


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
    first_evidence: Path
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
    references = {
        "cache-on": {
            "ttft_ms": 100.0,
            "prefill_tps": 200.0,
            "decode_tps": 50.0,
        },
        "cache-off": {
            "ttft_ms": 150.0,
            "prefill_tps": 180.0,
            "decode_tps": 49.0,
        },
    }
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
            "schema_version: 1\n"
            f"profile: {name}\n"
            "requests:\n"
            "  - prompt: first\n"
            "  - prompt: second\n",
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
            "reference": references[name],
            "tolerance": 0.05,
            "cv_limit": 0.03,
        }
    supplemental = root / "benchmark/workloads/cache-on-hit.yaml"
    supplemental.write_text(
        "schema_version: 1\n"
        "profile: cache-on-hit\n"
        "requests:\n"
        "  - prompt: cached\n",
        encoding="utf-8",
    )
    profiles["cache-on"]["supplemental_workload"] = (
        supplemental.relative_to(root).as_posix()
    )
    profiles["cache-on"]["supplemental_workload_sha256"] = _sha256(
        supplemental
    )
    profiles["cache-on"]["supplemental_result"] = {
        "ttft_ms": 25.0,
        "prefill_tps": 800.0,
        "decode_tps": 55.0,
    }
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
            "certification": [
                {
                    "machine_id": "test14",
                    "hardware_fingerprint_sha256": "d" * 64,
                    "device_identity_commitment_sha256": sha256(
                        b"test14-device"
                    ).hexdigest(),
                    "profiles": {
                        "cache-on": {
                            "raw_results_sha256": sha256(
                                b"test14-cache-on"
                            ).hexdigest(),
                        },
                        "cache-off": {
                            "raw_results_sha256": sha256(
                                b"test14-cache-off"
                            ).hexdigest(),
                        },
                    },
                }
            ],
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
    memory_mib = 122880
    total_memory_bytes = memory_mib * 1024 * 1024
    available_memory_bytes = 100_000_000_000
    actual_hardware = {
        "accelerator": "NVIDIA GB10",
        "architecture": "aarch64",
        "cuda_version": "13.0",
        "driver": "580.00",
        "firmware_version": "96.10.00.00.01",
        "kernel": "6.8.0",
        "memory_mib": memory_mib,
        "os": "linux",
    }
    fingerprint = sha256(
        json.dumps(
            actual_hardware,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    commitment = sha256(b"test15-device").hexdigest()
    host = {
        "strict_ok": True,
        "os": actual_hardware["os"],
        "architecture": actual_hardware["architecture"],
        "kernel": actual_hardware["kernel"],
        "docker_architecture": "aarch64",
        "accelerator": actual_hardware["accelerator"],
        "driver": actual_hardware["driver"],
        "total_memory_bytes": total_memory_bytes,
        "memory_mib": memory_mib,
        "memory_free_mib": (
            available_memory_bytes // (1024 * 1024)
        ),
        "available_memory_bytes": available_memory_bytes,
        "temperature_c": 45,
        "cuda_version": actual_hardware["cuda_version"],
        "firmware_version": actual_hardware["firmware_version"],
        "nvidia_container_runtime": True,
        "thermal_slowdown_active": False,
        "power_supply_attested": True,
        "free_bytes": 200_000_000_000,
        "issues": [],
        "hardware_fingerprint_sha256": fingerprint,
        "device_identity_commitment_sha256": commitment,
    }
    first_commitment = sha256(b"test14-device").hexdigest()
    first_profiles: dict[str, dict[str, str]] = {}
    for name, metric_delta in (
        ("cache-on", -0.01),
        ("cache-off", 0.01),
    ):
        first_run = root / f".data/first/{name}"
        first_run.mkdir(parents=True, exist_ok=True)
        reference = raw_lock["profiles"][name]["reference"]  # type: ignore[index]
        first_raw = first_run / "raw-results.json"
        _write_json(
            first_raw,
            {
                "core": [
                    {
                        "round": round_number,
                        "request": request_number,
                        "ttft_ms": (
                            reference["ttft_ms"]
                            * (1 + metric_delta)
                        ),
                        "prefill_tps": (
                            reference["prefill_tps"]
                            * (1 - metric_delta)
                        ),
                        "decode_tps": (
                            reference["decode_tps"]
                            * (1 - metric_delta)
                        ),
                    }
                    for round_number in (1, 2, 3)
                    for request_number in (0, 1)
                ],
                "supplemental": (
                    [
                        {
                            "round": round_number,
                            "request": 0,
                            "ttft_ms": 25.0,
                            "prefill_tps": 800.0,
                            "decode_tps": 55.0,
                        }
                        for round_number in (1, 2, 3)
                    ]
                    if name == "cache-on"
                    else None
                ),
            },
        )
        first_environment = first_run / "environment.json"
        first_host = dict(host)
        first_host[
            "device_identity_commitment_sha256"
        ] = first_commitment
        _write_json(
            first_environment,
            {
                "release": "v1.0.0",
                "profile": name,
                "host": first_host,
            },
        )
        locked_profile = raw_lock["profiles"][name]  # type: ignore[index]
        first_profiles[name] = {
            "status": "REPRODUCED",
            "raw_results": first_raw.relative_to(root).as_posix(),
            "environment": (
                first_environment.relative_to(root).as_posix()
            ),
            "profile_sha256": locked_profile["profile_sha256"],
            "compose_sha256": locked_profile["compose_sha256"],
            "workload_sha256": locked_profile["workload_sha256"],
        }
    raw_lock["provenance"]["certification"] = [  # type: ignore[index]
        {
            "machine_id": "test14",
            "hardware_fingerprint_sha256": fingerprint,
            "device_identity_commitment_sha256": first_commitment,
            "profiles": {
                name: {
                    "raw_results_sha256": _sha256(
                        root / first_profiles[name]["raw_results"]
                    )
                }
                for name in ("cache-on", "cache-off")
            },
        }
    ]
    first_evidence = root / ".data/first/test14.json"
    _write_json(
        first_evidence,
        {
            "schema_version": 1,
            "machine_id": "test14",
            "release": "v1.0.0",
            "image_ref": raw_lock["profiles"]["cache-on"]["image"]["ref"],  # type: ignore[index]
            "hardware_fingerprint_sha256": fingerprint,
            "device_identity_commitment_sha256": first_commitment,
            "independent_physical_machine_attested": True,
            "profiles": first_profiles,
        },
    )
    _write_yaml(candidate_lock, raw_lock)
    runs: dict[str, Path] = {}
    for name in ("cache-on", "cache-off"):
        run_dir = root / f".data/second/{name}"
        reference = raw_lock["profiles"][name]["reference"]  # type: ignore[index]
        write_run_artifacts(
            run_dir=run_dir,
            lock_path=candidate_lock,
            release="v1.0.0",
            profile=name,
            host_report=host,
            raw_rows=[
                {
                    "round": round_number,
                    "request": request_number,
                    "ttft_ms": reference["ttft_ms"],
                    "prefill_tps": reference["prefill_tps"],
                    "decode_tps": reference["decode_tps"],
                }
                for round_number in (1, 2, 3)
                for request_number in (0, 1)
            ],
            supplemental_rows=(
                [
                    {
                        "round": round_number,
                        "request": 0,
                        "ttft_ms": 25.0,
                        "prefill_tps": 800.0,
                        "decode_tps": 55.0,
                    }
                    for round_number in (1, 2, 3)
                ]
                if name == "cache-on"
                else None
            ),
            evaluation=None,
            status="REPRODUCED",
        )
        runs[name] = run_dir
    return EvidenceFixture(
        root=root,
        candidate_lock=candidate_lock,
        first_evidence=first_evidence,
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


def _write_candidate_and_run_locks(
    fixture: EvidenceFixture,
    raw_lock: dict[str, object],
) -> None:
    _write_yaml(fixture.candidate_lock, raw_lock)
    for run in (fixture.cache_on_run, fixture.cache_off_run):
        shutil.copyfile(
            fixture.candidate_lock,
            run / "release-lock.yaml",
        )


def _output_artifacts(fixture: EvidenceFixture) -> list[Path]:
    candidates = [
        fixture.output,
        *fixture.output.parent.glob(
            f".{fixture.output.name}.tmp-*"
        ),
        *fixture.output.parent.glob(
            ".certification-abandoned-*"
        ),
    ]
    return [path for path in candidates if path.exists()]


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


def test_supports_repository_root_output(
    evidence_fixture: EvidenceFixture,
) -> None:
    output = evidence_fixture.root / "test15.json"

    result = _prepare(evidence_fixture, output=output)

    assert _read_json(output) == result


def test_supports_repository_root_candidate_lock(
    evidence_fixture: EvidenceFixture,
) -> None:
    candidate = evidence_fixture.root / "release-lock.yaml"
    evidence_fixture.candidate_lock.rename(candidate)
    for run in (
        evidence_fixture.cache_on_run,
        evidence_fixture.cache_off_run,
    ):
        shutil.copyfile(candidate, run / "release-lock.yaml")

    result = _prepare(
        evidence_fixture,
        candidate_lock=candidate,
    )

    assert result["machine_id"] == "test15"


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


@pytest.mark.parametrize("entry_count", (0, 2))
def test_requires_exactly_one_candidate_first_machine_certification(
    evidence_fixture: EvidenceFixture,
    entry_count: int,
) -> None:
    raw_lock = yaml.safe_load(
        evidence_fixture.candidate_lock.read_text(encoding="utf-8")
    )
    first = raw_lock["provenance"]["certification"][0]
    raw_lock["provenance"]["certification"] = [
        dict(first) for _ in range(entry_count)
    ]
    _write_candidate_and_run_locks(evidence_fixture, raw_lock)

    _assert_rejected(evidence_fixture, "first-machine certification")


def test_rejects_second_machine_id_equal_to_candidate_first_machine(
    evidence_fixture: EvidenceFixture,
) -> None:
    _assert_rejected(
        evidence_fixture,
        "machine.*distinct",
        machine_id="test14",
    )


def test_rejects_second_device_commitment_equal_to_first_machine(
    evidence_fixture: EvidenceFixture,
) -> None:
    raw_lock = yaml.safe_load(
        evidence_fixture.candidate_lock.read_text(encoding="utf-8")
    )
    first_commitment = raw_lock["provenance"]["certification"][0][
        "device_identity_commitment_sha256"
    ]
    for run in (
        evidence_fixture.cache_on_run,
        evidence_fixture.cache_off_run,
    ):
        _mutate_json(
            run / "environment.json",
            lambda document: document["host"].__setitem__(
                "device_identity_commitment_sha256",
                first_commitment,
            ),
        )

    _assert_rejected(evidence_fixture, "device.*distinct")


@pytest.mark.parametrize("profile", ("cache-on", "cache-off"))
def test_rejects_second_raw_hash_equal_to_first_machine(
    evidence_fixture: EvidenceFixture,
    profile: str,
) -> None:
    raw_lock = yaml.safe_load(
        evidence_fixture.candidate_lock.read_text(encoding="utf-8")
    )
    raw_lock["provenance"]["certification"][0]["profiles"][profile][
        "raw_results_sha256"
    ] = _sha256(
        evidence_fixture.root
        / f".data/second/{profile}/raw-results.json"
    )
    _write_candidate_and_run_locks(evidence_fixture, raw_lock)

    _assert_rejected(evidence_fixture, "raw results.*distinct")


def test_rejects_cache_on_results_claimed_as_cache_off(
    evidence_fixture: EvidenceFixture,
) -> None:
    cache_on_raw = (
        evidence_fixture.cache_on_run / "raw-results.json"
    )
    shutil.copyfile(
        cache_on_raw,
        evidence_fixture.cache_off_run / "raw-results.json",
    )
    raw_lock = yaml.safe_load(
        evidence_fixture.candidate_lock.read_text(encoding="utf-8")
    )
    raw_lock["profiles"]["cache-off"]["reference"] = dict(
        raw_lock["profiles"]["cache-on"]["reference"]
    )
    _write_candidate_and_run_locks(evidence_fixture, raw_lock)

    _assert_rejected(evidence_fixture, "supplemental")


def test_rejects_overflowing_candidate_numeric_value(
    evidence_fixture: EvidenceFixture,
) -> None:
    raw_lock = yaml.safe_load(
        evidence_fixture.candidate_lock.read_text(encoding="utf-8")
    )
    raw_lock["hardware"]["minimum_free_bytes"] = float("inf")
    _write_yaml(evidence_fixture.candidate_lock, raw_lock)

    _assert_rejected(evidence_fixture, "candidate lock is invalid")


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


@pytest.mark.parametrize(
    "machine_id",
    (
        "h" + "f_abcdefghijklmnopqrstuvwxyz",
        "gh" + "p_abcdefghijklmnopqrstuvwxyz",
        "github" + "_pat_abcdefghijklmnopqrstuvwxyz",
        "machine-gh" + "p_abcdefghijklmnopqrstuvwxyz",
        "x.github" + "_pat_abcdefghijklmnopqrstuvwxyz",
    ),
)
def test_rejects_token_shaped_machine_id(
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
    ("field", "value"),
    (
        ("os", "darwin"),
        ("architecture", "x86_64"),
        ("docker_architecture", "amd64"),
        ("accelerator", "NVIDIA A100"),
        ("driver", "579.00"),
        ("kernel", "6.7.0"),
        ("cuda_version", "12.8"),
        ("firmware_version", "00.00.00.00.00"),
        ("total_memory_bytes", 1),
        ("memory_mib", 119999),
        ("available_memory_bytes", 130_000_000_000),
        ("memory_free_mib", 0),
        ("temperature_c", -1),
        ("temperature_c", 81),
        ("nvidia_container_runtime", False),
        ("thermal_slowdown_active", True),
        ("power_supply_attested", False),
        ("free_bytes", 159_999_999_999),
    ),
)
def test_rejects_host_that_does_not_match_candidate_hardware(
    evidence_fixture: EvidenceFixture,
    field: str,
    value: object,
) -> None:
    def mutate(document: dict[str, object]) -> None:
        host = document["host"]
        assert isinstance(host, dict)
        host[field] = value

    _mutate_json(
        evidence_fixture.cache_on_run / "environment.json",
        mutate,
    )
    _assert_rejected(evidence_fixture, "host")


def test_rejects_overflowing_host_numeric_value(
    evidence_fixture: EvidenceFixture,
) -> None:
    def mutate(document: dict[str, object]) -> None:
        host = document["host"]
        assert isinstance(host, dict)
        host["total_memory_bytes"] = float("inf")

    _mutate_json(
        evidence_fixture.cache_on_run / "environment.json",
        mutate,
    )
    _assert_rejected(evidence_fixture, "host")


@pytest.mark.parametrize(
    ("field", "value", "match"),
    (
        (
            "hardware_fingerprint_sha256",
            "d" * 64,
            "host.*candidate hardware",
        ),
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


@pytest.mark.parametrize(
    "invalid_rows",
    (
        ["garbage"],
        [
            {
                "round": 1,
                "ttft_ms": 100.0,
                "prefill_tps": 200.0,
            },
            {
                "round": 2,
                "ttft_ms": 100.0,
                "prefill_tps": 200.0,
                "decode_tps": 50.0,
            },
            {
                "round": 3,
                "ttft_ms": 100.0,
                "prefill_tps": 200.0,
                "decode_tps": 50.0,
            },
        ],
        [
            {
                "round": round_number,
                "ttft_ms": float("nan"),
                "prefill_tps": 200.0,
                "decode_tps": 50.0,
            }
            for round_number in (1, 2, 3)
        ],
        [
            {
                "round": round_number,
                "ttft_ms": 100.0,
                "prefill_tps": -1.0,
                "decode_tps": 50.0,
            }
            for round_number in (1, 2, 3)
        ],
    ),
    ids=("garbage-row", "missing-metric", "nonfinite", "negative"),
)
def test_rejects_invalid_raw_benchmark_rows(
    evidence_fixture: EvidenceFixture,
    invalid_rows: object,
) -> None:
    _write_json(
        evidence_fixture.cache_on_run / "raw-results.json",
        {"core": invalid_rows},
    )
    _assert_rejected(evidence_fixture, "raw results")


@pytest.mark.parametrize("artifact", ("raw-results", "environment"))
@pytest.mark.parametrize(
    "private_value",
    (
        "gh" + "p_abcdefghijklmnopqrstuvwxyz",
        "h" + "f_abcdefghijklmnopqrstuvwxyz",
        "github" + "_pat_abcdefghijklmnopqrstuvwxyz",
        "connect 192." + "168.10.24 now",
        "/" + "Users/private-user/model",
        "/" + "home/private-user/model",
        "pass" + "word=unpublished-value",
        "sec" + "ret: unpublished-value",
    ),
)
def test_rejects_private_text_in_referenced_artifact_snapshot(
    evidence_fixture: EvidenceFixture,
    artifact: str,
    private_value: str,
) -> None:
    path = evidence_fixture.cache_on_run / f"{artifact}.json"
    _mutate_json(
        path,
        lambda document: document.__setitem__(
            "unused_private_field",
            private_value,
        ),
    )

    _assert_rejected(evidence_fixture, "public")


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("round", float("inf")),
        ("ttft_ms", 10**400),
    ),
    ids=("round-overflow", "metric-overflow"),
)
def test_rejects_overflowing_raw_benchmark_values(
    evidence_fixture: EvidenceFixture,
    field: str,
    value: object,
) -> None:
    rows = [
        {
            "round": round_number,
            "ttft_ms": 100.0,
            "prefill_tps": 200.0,
            "decode_tps": 50.0,
        }
        for round_number in (1, 2, 3)
    ]
    rows[0][field] = value
    raw_results = _read_json(
        evidence_fixture.cache_on_run / "raw-results.json"
    )
    raw_results["core"] = rows
    _write_json(
        evidence_fixture.cache_on_run / "raw-results.json",
        raw_results,
    )

    _assert_rejected(evidence_fixture, "raw results")


@pytest.mark.parametrize(
    "rounds",
    ((1, 1, 2), (1, 2), (1, 2, 3, 4)),
    ids=("duplicate-and-missing", "missing", "extra"),
)
def test_rejects_raw_benchmark_with_wrong_round_set(
    evidence_fixture: EvidenceFixture,
    rounds: tuple[int, ...],
) -> None:
    rows = [
        {
            "round": round_number,
            "ttft_ms": 100.0,
            "prefill_tps": 200.0,
            "decode_tps": 50.0,
        }
        for round_number in rounds
    ]
    raw_results = _read_json(
        evidence_fixture.cache_on_run / "raw-results.json"
    )
    raw_results["core"] = rows
    _write_json(
        evidence_fixture.cache_on_run / "raw-results.json",
        raw_results,
    )
    _assert_rejected(evidence_fixture, "exactly.*rounds")


@pytest.mark.parametrize(
    "mutate",
    (
        pytest.param(
            lambda rows: [rows[0], rows[0], *rows[2:]],
            id="duplicate-and-missing-request",
        ),
        pytest.param(
            lambda rows: [
                *rows,
                {
                    "round": 1,
                    "request": 2,
                    "ttft_ms": 100.0,
                    "prefill_tps": 200.0,
                    "decode_tps": 50.0,
                },
            ],
            id="extra-request",
        ),
    ),
)
def test_preparation_rejects_rows_outside_locked_workload_coverage(
    evidence_fixture: EvidenceFixture,
    mutate: Callable[[list[dict[str, object]]], list[dict[str, object]]],
) -> None:
    path = evidence_fixture.cache_on_run / "raw-results.json"
    document = _read_json(path)
    core = document["core"]
    assert isinstance(core, list)
    rows = [dict(item) for item in core if isinstance(item, dict)]
    _write_json(path, {"core": mutate(rows), "supplemental": None})

    _assert_rejected(evidence_fixture, "workload coverage")


@pytest.mark.parametrize(
    ("profile", "mutation"),
    (
        ("cache-on", "missing"),
        ("cache-on", "duplicate"),
        ("cache-off", "unexpected"),
    ),
    ids=("cache-on-missing", "cache-on-duplicate", "cache-off-unexpected"),
)
def test_preparation_binds_certification_supplemental_rows_to_profile(
    evidence_fixture: EvidenceFixture,
    profile: str,
    mutation: str,
) -> None:
    path = (
        evidence_fixture.cache_on_run
        if profile == "cache-on"
        else evidence_fixture.cache_off_run
    ) / "raw-results.json"
    document = _read_json(path)
    if mutation == "missing":
        document.pop("supplemental")
    elif mutation == "duplicate":
        supplemental = document["supplemental"]
        assert isinstance(supplemental, list)
        document["supplemental"] = [
            supplemental[0], supplemental[0], *supplemental[2:]
        ]
    else:
        document["supplemental"] = [
            {
                "round": 1,
                "request": 0,
                "ttft_ms": 25.0,
                "prefill_tps": 800.0,
                "decode_tps": 55.0,
            }
        ]
    _write_json(path, document)

    _assert_rejected(evidence_fixture, "supplemental")


def test_preparation_rejects_negative_certification_supplemental_metrics(
    evidence_fixture: EvidenceFixture,
) -> None:
    path = evidence_fixture.cache_on_run / "raw-results.json"
    document = _read_json(path)
    supplemental = document["supplemental"]
    assert isinstance(supplemental, list)
    for row in supplemental:
        assert isinstance(row, dict)
        row.update(
            {
                "ttft_ms": -999.0,
                "prefill_tps": -999.0,
                "decode_tps": -999.0,
            }
        )
    _write_json(path, document)

    _assert_rejected(evidence_fixture, "supplemental")


@pytest.mark.parametrize(
    "ttft_values",
    (
        (90.0, 100.0, 110.0),
        (110.0, 110.0, 110.0),
    ),
    ids=("cv-above-limit", "outside-reference-tolerance"),
)
def test_rejects_raw_benchmark_that_does_not_reproduce_candidate(
    evidence_fixture: EvidenceFixture,
    ttft_values: tuple[float, float, float],
) -> None:
    rows = [
        {
            "round": round_number,
            "request": request_number,
            "ttft_ms": ttft,
            "prefill_tps": 200.0,
            "decode_tps": 50.0,
        }
        for round_number, ttft in zip((1, 2, 3), ttft_values, strict=True)
        for request_number in (0, 1)
    ]
    raw_results = _read_json(
        evidence_fixture.cache_on_run / "raw-results.json"
    )
    raw_results["core"] = rows
    _write_json(
        evidence_fixture.cache_on_run / "raw-results.json",
        raw_results,
    )
    _assert_rejected(evidence_fixture, "raw results.*REPRODUCED")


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


@pytest.mark.parametrize(
    ("location", "trigger_label"),
    (
        ("candidate", "candidate lock"),
        ("run", "cache-on run summary.json"),
        ("profile", "candidate cache-on profile"),
    ),
)
def test_rejects_intermediate_directory_symlink_swap_before_input_open(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
    location: str,
    trigger_label: str,
) -> None:
    fixture = evidence_fixture
    outside = fixture.root.parent / f"outside-{location}"
    if location == "candidate":
        victim = fixture.candidate_lock.parent.parent
    elif location == "run":
        victim = fixture.cache_on_run
    else:
        victim = fixture.root / "profiles/cache-on"
    shutil.copytree(victim, outside)
    backup = victim.with_name(f"{victim.name}-original")
    original_read = tool._read_snapshot
    swapped = False

    def swap_then_read(path: Path, label: str):
        nonlocal swapped
        if not swapped and label == trigger_label:
            victim.rename(backup)
            victim.symlink_to(outside, target_is_directory=True)
            swapped = True
        return original_read(path, label)

    monkeypatch.setattr(tool, "_read_snapshot", swap_then_read)

    with pytest.raises(tool.EvidenceError):
        _prepare(fixture)

    assert swapped
    assert not fixture.output.exists()


def test_output_parent_intermediate_symlink_swap_never_publishes_outside(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = evidence_fixture
    victim = fixture.root / ".data"
    outside = fixture.root.parent / "outside-data"
    shutil.copytree(victim, outside)
    backup = fixture.root / ".data-original"
    original_write = tool._atomic_write_json

    def swap_then_write(*args: object, **kwargs: object) -> None:
        victim.rename(backup)
        victim.symlink_to(outside, target_is_directory=True)
        original_write(*args, **kwargs)

    monkeypatch.setattr(tool, "_atomic_write_json", swap_then_write)

    with pytest.raises(tool.EvidenceError):
        _prepare(fixture)

    assert not (outside / "second/test15.json").exists()


def test_rejects_run_directory_regular_replacement_before_artifact_open(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = evidence_fixture
    victim = fixture.cache_on_run
    backup = victim.with_name("cache-on-original")
    original_read = tool._read_snapshot
    replaced = False

    def replace_then_read(path: Path, label: str):
        nonlocal replaced
        if not replaced and label == "cache-on run summary.json":
            victim.rename(backup)
            shutil.copytree(backup, victim)
            replaced = True
        return original_read(path, label)

    monkeypatch.setattr(tool, "_read_snapshot", replace_then_read)

    with pytest.raises(
        tool.EvidenceError,
        match="directory changed",
    ):
        _prepare(fixture)

    assert replaced
    assert not fixture.output.exists()


def test_output_parent_move_outside_repository_is_rejected(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = evidence_fixture
    output_parent = fixture.root / "publish"
    output_parent.mkdir()
    outside = fixture.root.parent / "moved-publish"
    original_write = tool._atomic_write_json

    def move_then_write(*args: object, **kwargs: object) -> None:
        output_parent.rename(outside)
        original_write(*args, **kwargs)

    monkeypatch.setattr(tool, "_atomic_write_json", move_then_write)

    with pytest.raises(
        tool.EvidenceError,
        match="output parent changed",
    ):
        _prepare(fixture, output=output_parent / "test15.json")

    assert not (outside / "test15.json").exists()


def test_rejects_private_text_in_emitted_artifact_path(
    evidence_fixture: EvidenceFixture,
) -> None:
    unsafe_run = (
        evidence_fixture.root
        / ("alt/" + "Users/private-user/cache-on")
    )
    unsafe_run.parent.mkdir(parents=True)
    evidence_fixture.cache_on_run.rename(unsafe_run)

    _assert_rejected(
        evidence_fixture,
        "public",
        cache_on_run=unsafe_run,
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


@pytest.mark.parametrize(
    ("artifact", "size"),
    (
        ("candidate", 5 * 1024 * 1024),
        ("environment", 3 * 1024 * 1024),
        ("raw-results", 33 * 1024 * 1024),
        ("profile", 3 * 1024 * 1024),
    ),
)
def test_rejects_oversized_or_sparse_input_before_reading(
    evidence_fixture: EvidenceFixture,
    artifact: str,
    size: int,
) -> None:
    paths = {
        "candidate": evidence_fixture.candidate_lock,
        "environment": (
            evidence_fixture.cache_on_run / "environment.json"
        ),
        "raw-results": (
            evidence_fixture.cache_on_run / "raw-results.json"
        ),
        "profile": (
            evidence_fixture.root / "profiles/cache-on/profile.yaml"
        ),
    }
    with paths[artifact].open("r+b") as handle:
        handle.truncate(size)

    _assert_rejected(evidence_fixture, "size limit")


def test_cli_deep_json_error_is_controlled_and_path_safe(
    evidence_fixture: EvidenceFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_results = evidence_fixture.cache_on_run / "raw-results.json"
    raw_results.write_text(
        '{"core":' + ("[" * 5000) + "0" + ("]" * 5000) + "}",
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
    assert "traceback" not in captured.err.lower()
    assert str(evidence_fixture.root) not in captured.err
    assert _output_artifacts(evidence_fixture) == []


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


def test_rejects_existing_output_without_clobbering_it(
    evidence_fixture: EvidenceFixture,
) -> None:
    original = b"existing certification evidence\n"
    evidence_fixture.output.write_bytes(original)

    with pytest.raises(tool.EvidenceError, match="must not already exist"):
        _prepare(evidence_fixture)

    assert evidence_fixture.output.read_bytes() == original


@pytest.mark.parametrize("location", ("cache-on-run", "candidate-handoff"))
def test_rejects_output_inside_protected_input_directories(
    evidence_fixture: EvidenceFixture,
    location: str,
) -> None:
    if location == "cache-on-run":
        output = evidence_fixture.cache_on_run / "test15.json"
    else:
        output = evidence_fixture.candidate_lock.parent / "test15.json"
    _assert_rejected(
        evidence_fixture,
        "protected input directory",
        output=output,
    )


def test_rejects_case_variant_output_inside_run_directory(
    evidence_fixture: EvidenceFixture,
) -> None:
    alias = evidence_fixture.cache_on_run.with_name(
        evidence_fixture.cache_on_run.name.upper()
    )
    if not alias.exists():
        pytest.skip("filesystem is case-sensitive")

    _assert_rejected(
        evidence_fixture,
        "protected input directory",
        output=alias / "test15.json",
    )


def test_rejects_supplemental_workload_checkout_drift(
    evidence_fixture: EvidenceFixture,
) -> None:
    (
        evidence_fixture.root / "benchmark/workloads/cache-on-hit.yaml"
    ).write_text("changed: true\n", encoding="utf-8")
    _assert_rejected(evidence_fixture, "supplemental workload.*changed")


@pytest.mark.parametrize(
    "changed_input",
    ("raw-results", "environment", "candidate-lock", "locked-profile"),
)
def test_rejects_input_mutation_after_snapshot(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
    changed_input: str,
) -> None:
    paths = {
        "raw-results": (
            evidence_fixture.cache_on_run / "raw-results.json"
        ),
        "environment": (
            evidence_fixture.cache_off_run / "environment.json"
        ),
        "candidate-lock": evidence_fixture.candidate_lock,
        "locked-profile": (
            evidence_fixture.root / "profiles/cache-off/profile.yaml"
        ),
    }
    changed_path = paths[changed_input]
    original_write = tool._atomic_write_json

    def mutate_then_write(*args: object, **kwargs: object) -> None:
        changed_path.write_bytes(changed_path.read_bytes() + b"\n")
        original_write(*args, **kwargs)

    monkeypatch.setattr(tool, "_atomic_write_json", mutate_then_write)

    with pytest.raises(tool.EvidenceError, match="changed during validation"):
        _prepare(evidence_fixture)

    assert not evidence_fixture.output.exists()


def test_rejects_temporary_output_swap_before_publication(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = evidence_fixture
    original_files = {
        path.relative_to(fixture.root): path.read_bytes()
        for path in fixture.root.rglob("*")
        if path.is_file()
    }
    original_publish = tool._rename_noreplace
    swapped = False

    def swap_temporary_name_then_publish(
        parent_descriptor: int,
        source: str,
        destination: str,
    ) -> None:
        nonlocal swapped
        if not swapped:
            temporary = fixture.output.parent / source
            temporary.unlink()
            os.link(fixture.candidate_lock, temporary)
            swapped = True
        original_publish(parent_descriptor, source, destination)

    monkeypatch.setattr(
        tool,
        "_rename_noreplace",
        swap_temporary_name_then_publish,
    )

    with pytest.raises(tool.EvidenceError, match="publication identity"):
        _prepare(fixture)

    assert swapped
    for relative, content in original_files.items():
        assert (fixture.root / relative).read_bytes() == content
    substituted_names = [
        fixture.output,
        *fixture.output.parent.glob(
            f".{fixture.output.name}.tmp-*"
        ),
        *fixture.output.parent.glob(
            ".certification-abandoned-*"
        ),
    ]
    substituted_names = [
        path for path in substituted_names if path.exists()
    ]
    assert substituted_names
    assert all(
        path.is_file() and path.samefile(fixture.candidate_lock)
        for path in substituted_names
    )


def test_rollback_does_not_unlink_renamed_protected_input(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = evidence_fixture
    protected = (
        fixture.root / "benchmark/workloads/cache-on-hit.yaml"
    )
    protected_content = protected.read_bytes()
    original_publish = tool._rename_noreplace
    swapped = False

    def rename_protected_then_publish(
        parent_descriptor: int,
        source: str,
        destination: str,
    ) -> None:
        nonlocal swapped
        if not swapped:
            temporary = fixture.output.parent / source
            temporary.unlink()
            protected.rename(temporary)
            swapped = True
        original_publish(parent_descriptor, source, destination)

    monkeypatch.setattr(
        tool,
        "_rename_noreplace",
        rename_protected_then_publish,
    )

    with pytest.raises(tool.EvidenceError, match="publication identity"):
        _prepare(fixture)

    assert swapped
    surviving_names = [
        fixture.output,
        *fixture.output.parent.glob(
            f".{fixture.output.name}.tmp-*"
        ),
        *fixture.output.parent.glob(
            ".certification-abandoned-*"
        ),
    ]
    assert any(
        path.is_file() and path.read_bytes() == protected_content
        for path in surviving_names
    )


def test_success_never_unlinks_temporary_name_by_path(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = evidence_fixture
    protected = (
        fixture.root / "benchmark/workloads/cache-on-hit.yaml"
    )
    protected_content = protected.read_bytes()
    original_unlink = os.unlink
    intercepted = False

    def substitute_before_unlink(
        path: str | os.PathLike[str],
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal intercepted
        path_text = os.fspath(path)
        if (
            not intercepted
            and path_text.startswith(f".{fixture.output.name}.tmp-")
        ):
            assert dir_fd is not None
            original_unlink(path_text, dir_fd=dir_fd)
            protected.rename(fixture.output.parent / path_text)
            intercepted = True
        original_unlink(path_text, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", substitute_before_unlink)

    _prepare(fixture)

    assert intercepted is False
    assert protected.read_bytes() == protected_content


def test_failure_never_unlinks_temporary_name_by_path(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = evidence_fixture
    protected = (
        fixture.root / "benchmark/workloads/cache-on-hit.yaml"
    )
    protected_content = protected.read_bytes()
    original_unlink = os.unlink
    intercepted = False

    def substitute_before_unlink(
        path: str | os.PathLike[str],
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal intercepted
        path_text = os.fspath(path)
        if (
            not intercepted
            and path_text.startswith(f".{fixture.output.name}.tmp-")
        ):
            assert dir_fd is not None
            original_unlink(path_text, dir_fd=dir_fd)
            protected.rename(fixture.output.parent / path_text)
            intercepted = True
        original_unlink(path_text, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", substitute_before_unlink)

    def fail_fsync(_descriptor: int) -> None:
        raise OSError("injected fsync failure")

    monkeypatch.setattr(os, "fsync", fail_fsync)

    with pytest.raises(tool.EvidenceError, match="unable to write output"):
        _prepare(fixture)

    assert intercepted is False
    assert protected.read_bytes() == protected_content
    assert _output_artifacts(fixture) == []


def test_write_failure_leaves_no_output_or_rollback_artifact(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_write(_descriptor: int, _content: bytes) -> int:
        raise OSError("injected write failure")

    monkeypatch.setattr(os, "write", fail_write)

    with pytest.raises(tool.EvidenceError, match="unable to write output"):
        _prepare(evidence_fixture)

    assert _output_artifacts(evidence_fixture) == []


def test_publish_precondition_race_cleans_owned_temporary_file(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = evidence_fixture
    existing = b"concurrent destination\n"
    original_publish = tool._rename_noreplace
    created = False

    def create_destination_then_publish(
        parent_descriptor: int,
        source: str,
        destination: str,
    ) -> None:
        nonlocal created
        if not created:
            fixture.output.write_bytes(existing)
            created = True
        original_publish(parent_descriptor, source, destination)

    monkeypatch.setattr(
        tool,
        "_rename_noreplace",
        create_destination_then_publish,
    )

    with pytest.raises(tool.EvidenceError, match="must not already exist"):
        _prepare(fixture)

    assert created
    assert fixture.output.read_bytes() == existing
    assert not list(
        fixture.output.parent.glob(
            f".{fixture.output.name}.tmp-*"
        )
    )
    assert not list(
        fixture.output.parent.glob(
            ".certification-abandoned-*"
        )
    )


def test_publish_capability_failure_precedes_temporary_creation(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*_args: object, **_kwargs: object) -> None:
        raise tool.EvidenceError(
            "atomic no-clobber publication is unavailable"
        )

    monkeypatch.setattr(
        tool,
        "_require_exclusive_publish_capability",
        unavailable,
    )

    with pytest.raises(tool.EvidenceError, match="unavailable"):
        _prepare(evidence_fixture)

    assert _output_artifacts(evidence_fixture) == []


def test_unsupported_filesystem_is_detected_before_output_temporary(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unsupported(
        _parent_descriptor: int,
        source: str,
        _destination: str,
    ) -> int:
        if source.startswith(".certification-capability-source-"):
            return errno.ENOENT
        return errno.EINVAL

    monkeypatch.setattr(
        certification_io,
        "_native_rename_noreplace",
        unsupported,
    )

    with pytest.raises(tool.EvidenceError, match="unavailable"):
        _prepare(evidence_fixture)

    assert _output_artifacts(evidence_fixture) == []
    assert not list(
        evidence_fixture.output.parent.glob(
            ".certification-capability-*"
        )
    )


def test_direct_close_failure_after_publication_has_no_live_destination(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_verify = tool._verify_published_output
    original_close = os.close
    publication_verified = False
    failed = False

    def verify_then_arm(*args: object, **kwargs: object) -> None:
        nonlocal publication_verified
        original_verify(*args, **kwargs)
        publication_verified = True

    def fail_direct_close(descriptor: int) -> None:
        nonlocal failed
        if publication_verified and not failed:
            failed = True
            raise OSError("injected direct close failure")
        original_close(descriptor)

    monkeypatch.setattr(
        tool,
        "_verify_published_output",
        verify_then_arm,
    )
    monkeypatch.setattr(
        tool,
        "_close_fd",
        lambda descriptor: original_close(descriptor),
    )
    monkeypatch.setattr(os, "close", fail_direct_close)

    with pytest.raises(tool.EvidenceError, match="unable"):
        _prepare(evidence_fixture)

    assert failed
    assert not evidence_fixture.output.exists()


@pytest.mark.parametrize("failure_call", (1, 2))
def test_fsync_failure_leaves_no_output_or_temporary_file(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
    failure_call: int,
) -> None:
    original_fsync = os.fsync
    calls = 0

    def fail_fsync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == failure_call:
            raise OSError("injected fsync failure")
        original_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fail_fsync)

    with pytest.raises(tool.EvidenceError, match="unable to write output"):
        _prepare(evidence_fixture)

    assert _output_artifacts(evidence_fixture) == []


@pytest.mark.parametrize("failure_call", (1, 2))
def test_close_failure_leaves_no_output_or_temporary_file(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
    failure_call: int,
) -> None:
    original_close = tool._close_fd
    calls = 0

    def fail_close(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == failure_call:
            raise OSError("injected close failure")
        original_close(descriptor)

    monkeypatch.setattr(tool, "_close_fd", fail_close)

    with pytest.raises(tool.EvidenceError, match="unable to write output"):
        _prepare(evidence_fixture)

    assert _output_artifacts(evidence_fixture) == []


def test_close_then_raise_still_rolls_back_published_output(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_close = tool._close_fd
    calls = 0

    def close_then_fail(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        original_close(descriptor)
        if calls == 2:
            raise OSError("injected post-close failure")

    monkeypatch.setattr(tool, "_close_fd", close_then_fail)

    with pytest.raises(tool.EvidenceError, match="unable to write output"):
        _prepare(evidence_fixture)

    assert _output_artifacts(evidence_fixture) == []


@pytest.mark.parametrize(
    ("site", "label", "occurrence"),
    (
        ("run-directory", "cache-on run", 1),
        (
            "candidate-directory",
            "protected input directory",
            1,
        ),
        (
            "protected-directory-check",
            "protected input directory",
            2,
        ),
        (
            "directory-revalidation",
            "protected input directory",
            4,
        ),
        ("output-parent-revalidation", "output parent", 1),
    ),
)
def test_validation_descriptor_close_failure_is_controlled(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    label: str,
    occurrence: int,
) -> None:
    fixture = evidence_fixture
    original_files = {
        path.relative_to(fixture.root): path.read_bytes()
        for path in fixture.root.rglob("*")
        if path.is_file()
    }
    original_open_directory = (
        certification_io.RootedRepository.open_directory
    )
    original_close = os.close
    calls = 0
    target_descriptor: int | None = None
    failed = False

    def capture_descriptor(
        repository: certification_io.RootedRepository,
        value: Path,
        opened_label: str,
    ):
        nonlocal calls, target_descriptor
        result = original_open_directory(
            repository,
            value,
            opened_label,
        )
        if opened_label == label:
            calls += 1
            if calls == occurrence:
                target_descriptor = result[1]
        return result

    def close_then_fail(descriptor: int) -> None:
        nonlocal failed
        original_close(descriptor)
        if descriptor == target_descriptor and not failed:
            failed = True
            raise OSError(
                f"injected {site} descriptor close failure"
            )

    monkeypatch.setattr(
        certification_io.RootedRepository,
        "open_directory",
        capture_descriptor,
    )
    monkeypatch.setattr(os, "close", close_then_fail)

    with pytest.raises(
        tool.EvidenceError,
        match="unable to close certification descriptor",
    ):
        _prepare(fixture)

    assert target_descriptor is not None
    assert failed
    assert _output_artifacts(fixture) == []
    for relative, content in original_files.items():
        assert (fixture.root / relative).read_bytes() == content


def test_candidate_snapshot_descriptor_close_failure_is_controlled(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = evidence_fixture
    original_open = os.open
    original_close = os.close
    candidate_descriptor: int | None = None
    failed = False

    def capture_candidate(
        path: str | os.PathLike[str],
        *args: object,
        **kwargs: object,
    ) -> int:
        nonlocal candidate_descriptor
        descriptor = original_open(path, *args, **kwargs)
        if (
            candidate_descriptor is None
            and os.fspath(path) == fixture.candidate_lock.name
        ):
            candidate_descriptor = descriptor
        return descriptor

    def close_then_fail(descriptor: int) -> None:
        nonlocal failed
        original_close(descriptor)
        if descriptor == candidate_descriptor and not failed:
            failed = True
            raise OSError(
                "injected candidate snapshot close failure"
            )

    monkeypatch.setattr(os, "open", capture_candidate)
    monkeypatch.setattr(os, "close", close_then_fail)

    with pytest.raises(
        tool.EvidenceError,
        match="unable to close certification descriptor",
    ):
        _prepare(fixture)

    assert candidate_descriptor is not None
    assert failed
    assert _output_artifacts(fixture) == []


@pytest.mark.parametrize(
    ("label", "occurrence", "primary_message"),
    (
        (
            "protected input directory",
            2,
            "protected input directory changed",
        ),
        (
            "protected input directory",
            4,
            "protected input directory changed",
        ),
        ("output parent", 1, "output parent changed"),
    ),
)
def test_directory_close_failure_does_not_mask_primary_validation_error(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    occurrence: int,
    primary_message: str,
) -> None:
    original_open_directory = (
        certification_io.RootedRepository.open_directory
    )
    original_close = os.close
    calls = 0
    target_descriptor: int | None = None
    failed = False

    def replace_identity(
        repository: certification_io.RootedRepository,
        value: Path,
        opened_label: str,
    ):
        nonlocal calls, target_descriptor
        relative, descriptor, identity = original_open_directory(
            repository,
            value,
            opened_label,
        )
        if opened_label == label:
            calls += 1
            if calls == occurrence:
                target_descriptor = descriptor
                identity = (identity[0], identity[1] + 1)
        return relative, descriptor, identity

    def close_then_fail(descriptor: int) -> None:
        nonlocal failed
        original_close(descriptor)
        if descriptor == target_descriptor and not failed:
            failed = True
            raise OSError(
                "injected cleanup failure during primary validation"
            )

    monkeypatch.setattr(
        certification_io.RootedRepository,
        "open_directory",
        replace_identity,
    )
    monkeypatch.setattr(os, "close", close_then_fail)

    with pytest.raises(tool.EvidenceError, match=primary_message):
        _prepare(evidence_fixture)

    assert target_descriptor is not None
    assert failed
    assert _output_artifacts(evidence_fixture) == []


@pytest.mark.parametrize("resource", ("output-parent", "repository-root"))
def test_primary_validation_error_survives_cleanup_close_failure(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
    resource: str,
) -> None:
    original_close = os.close
    target_descriptor: int | None = None
    failed = False
    if resource == "output-parent":
        original_output_target = (
            certification_io.RootedRepository.output_target
        )

        def capture_output_target(
            repository: certification_io.RootedRepository,
            value: Path,
        ):
            nonlocal target_descriptor
            result = original_output_target(repository, value)
            target_descriptor = result.parent_descriptor
            return result

        monkeypatch.setattr(
            certification_io.RootedRepository,
            "output_target",
            capture_output_target,
        )
    else:
        original_init = certification_io.RootedRepository.__init__

        def capture_root(
            repository: certification_io.RootedRepository,
            root: Path,
        ) -> None:
            nonlocal target_descriptor
            original_init(repository, root)
            target_descriptor = repository.descriptor

        monkeypatch.setattr(
            certification_io.RootedRepository,
            "__init__",
            capture_root,
        )

    def close_then_fail(descriptor: int) -> None:
        nonlocal failed
        original_close(descriptor)
        if descriptor == target_descriptor and not failed:
            failed = True
            raise OSError(
                f"injected {resource} cleanup close failure"
            )

    monkeypatch.setattr(os, "close", close_then_fail)

    with pytest.raises(tool.EvidenceError, match="machine_id is invalid"):
        _prepare(evidence_fixture, machine_id="invalid machine id")

    assert target_descriptor is not None
    assert failed
    assert _output_artifacts(evidence_fixture) == []


def test_cli_validation_close_failure_is_path_safe(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = evidence_fixture
    original_open_directory = (
        certification_io.RootedRepository.open_directory
    )
    original_close = os.close
    target_descriptor: int | None = None
    failed = False

    def capture_run_descriptor(
        repository: certification_io.RootedRepository,
        value: Path,
        label: str,
    ):
        nonlocal target_descriptor
        result = original_open_directory(repository, value, label)
        if label == "cache-on run":
            target_descriptor = result[1]
        return result

    def close_then_fail(descriptor: int) -> None:
        nonlocal failed
        original_close(descriptor)
        if descriptor == target_descriptor and not failed:
            failed = True
            raise OSError("injected CLI descriptor close failure")

    monkeypatch.setattr(
        certification_io.RootedRepository,
        "open_directory",
        capture_run_descriptor,
    )
    monkeypatch.setattr(os, "close", close_then_fail)

    with pytest.raises(SystemExit) as raised:
        tool.main(
            [
                "--repository-root",
                str(fixture.root),
                "--candidate-lock",
                str(fixture.candidate_lock),
                "--machine-id",
                "test15",
                "--cache-on-run",
                str(fixture.cache_on_run),
                "--cache-off-run",
                str(fixture.cache_off_run),
                "--independent-physical-machine-attested",
                "--output",
                str(fixture.output),
            ]
        )

    captured = capsys.readouterr()
    assert raised.value.code == 2
    assert failed
    assert "traceback" not in captured.err.lower()
    assert str(fixture.root) not in captured.err
    assert _output_artifacts(fixture) == []


def test_successful_publication_ignores_repository_close_failure(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_init = certification_io.RootedRepository.__init__
    original_close = os.close
    root_descriptor: int | None = None
    failed = False

    def capture_root(
        repository: certification_io.RootedRepository,
        root: Path,
    ) -> None:
        nonlocal root_descriptor
        original_init(repository, root)
        root_descriptor = repository.descriptor

    def close_then_fail(descriptor: int) -> None:
        nonlocal failed
        original_close(descriptor)
        if descriptor == root_descriptor and not failed:
            failed = True
            raise OSError("injected post-publication root close failure")

    monkeypatch.setattr(
        certification_io.RootedRepository,
        "__init__",
        capture_root,
    )
    monkeypatch.setattr(os, "close", close_then_fail)

    result = _prepare(evidence_fixture)

    assert failed
    assert _read_json(evidence_fixture.output) == result


def test_successful_publication_ignores_final_rollback_fd_close_failure(
    evidence_fixture: EvidenceFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_verify = tool._verify_published_output
    original_dup = os.dup
    original_fsync = os.fsync
    original_close = os.close
    publication_verified = False
    final_fsync_complete = False
    rollback_descriptor: int | None = None
    failed = False

    def verify_then_arm(*args: object, **kwargs: object) -> None:
        nonlocal publication_verified
        original_verify(*args, **kwargs)
        publication_verified = True

    def capture_rollback(descriptor: int) -> int:
        nonlocal rollback_descriptor
        duplicated = original_dup(descriptor)
        if final_fsync_complete:
            rollback_descriptor = duplicated
        return duplicated

    def capture_final_fsync(descriptor: int) -> None:
        nonlocal final_fsync_complete
        original_fsync(descriptor)
        if publication_verified:
            final_fsync_complete = True

    def close_then_fail(descriptor: int) -> None:
        nonlocal failed
        original_close(descriptor)
        if descriptor == rollback_descriptor and not failed:
            failed = True
            raise OSError(
                "injected final rollback descriptor close failure"
            )

    monkeypatch.setattr(
        tool,
        "_verify_published_output",
        verify_then_arm,
    )
    monkeypatch.setattr(os, "dup", capture_rollback)
    monkeypatch.setattr(os, "fsync", capture_final_fsync)
    monkeypatch.setattr(os, "close", close_then_fail)

    result = _prepare(evidence_fixture)

    assert rollback_descriptor is not None
    assert failed
    assert _read_json(evidence_fixture.output) == result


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
    assert str(evidence_fixture.root) not in captured.err
    assert not evidence_fixture.output.exists()


def test_cli_numeric_parse_error_is_controlled_and_path_safe(
    evidence_fixture: EvidenceFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_results = evidence_fixture.cache_on_run / "raw-results.json"
    raw_results.write_text(
        '{"core":[{"round":' + ("9" * 5000) + "}]}",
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
    assert "traceback" not in captured.err.lower()
    assert str(evidence_fixture.root) not in captured.err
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


def test_prepared_evidence_passes_authoritative_materializer_certification(
    evidence_fixture: EvidenceFixture,
) -> None:
    fixture = evidence_fixture
    prepared = _prepare(fixture)
    raw_lock = yaml.safe_load(
        fixture.candidate_lock.read_text(encoding="utf-8")
    )

    evidence, paths = materializer._certification(
        {
            "certification_evidence": [
                fixture.first_evidence.relative_to(
                    fixture.root
                ).as_posix(),
                fixture.output.relative_to(fixture.root).as_posix()
            ]
        },
        fixture.root,
        "final",
        "v1.0.0",
        fixture.image_ref,
        raw_lock["profiles"],
        raw_lock["hardware"],
        fixture.fingerprint,
    )

    assert prepared["machine_id"] == "test15"
    assert [item["machine_id"] for item in evidence] == [
        "test14",
        "test15",
    ]
    assert set(evidence[1]["profiles"]) == {"cache-on", "cache-off"}
    assert len(
        {
            profile["raw_results_sha256"]
            for item in evidence
            for profile in item["profiles"].values()
        }
    ) == 4
    assert len(
        {
            item["device_identity_commitment_sha256"]
            for item in evidence
        }
    ) == 2
    assert fixture.output.relative_to(fixture.root).as_posix() in paths
