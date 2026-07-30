from __future__ import annotations

import importlib.util
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import pytest
import yaml

from qwen36_repro.lockfile import load_lock


def load_tool(name: str):
    path = Path("tools") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_yaml(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(value, sort_keys=False),
        encoding="utf-8",
    )


def _rows(
    ttft: float,
    prefill: float,
    decode: float,
    request_count: int = 2,
) -> list[dict[str, float]]:
    return [
        {
            "round": round_number,
            "request": request_number,
            "ttft_ms": ttft,
            "prefill_tps": prefill,
            "decode_tps": decode,
        }
        for round_number in (1, 2, 3)
        for request_number in range(request_count)
    ]


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def make_request(tmp_path: Path, *, state: str = "candidate") -> tuple[Path, Path]:
    manifest_tool = load_tool("make_model_manifest")
    root = tmp_path / "repo"
    evidence = root / "evidence"
    evidence.mkdir(parents=True)
    control_plane_files = (
        "pyproject.toml",
        "reproduce.sh",
        "benchmark/runner/client.py",
        "src/qwen36_repro/__init__.py",
        "src/qwen36_repro/cli.py",
        "src/qwen36_repro/download.py",
        "src/qwen36_repro/host.py",
        "src/qwen36_repro/image.py",
        "src/qwen36_repro/lockfile.py",
        "src/qwen36_repro/metrics.py",
        "src/qwen36_repro/report.py",
        "src/qwen36_repro/runtime.py",
        "src/qwen36_repro/server_state.py",
        "src/qwen36_repro/sources.py",
        "tools/capture_candidate_host.py",
        "tools/verify_final_release.py",
    )
    for relative in control_plane_files:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"fixture: {relative}\n", encoding="utf-8")
    (root / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")
    (root / "NOTICE").write_text("Third-party notices\n", encoding="utf-8")
    for relative in (
        "docs/licenses.md",
        "docs/en/licenses.md",
        "docs/zh-CN/licenses.md",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"license inventory: {relative}\n", encoding="utf-8")
    (root / "container").mkdir()
    (root / "container/source-manifest.txt").write_text(
        '{"schema_version":1}\n',
        encoding="utf-8",
    )
    (root / "benchmark/workloads").mkdir(parents=True)
    (root / "benchmark/workloads/cache-on.yaml").write_text(
        "profile: cache-on\nrequests:\n  - prompt: first\n  - prompt: second\n",
        encoding="utf-8",
    )
    (root / "benchmark/workloads/cache-on-hit.yaml").write_text(
        "profile: cache-on-hit\nrequests:\n  - prompt: cached\n",
        encoding="utf-8",
    )
    (root / "benchmark/workloads/cache-off.yaml").write_text(
        "profile: cache-off\nrequests:\n  - prompt: first\n  - prompt: second\n",
        encoding="utf-8",
    )

    models: dict[str, dict[str, object]] = {}
    for name, directory, repo in (
        ("main", "Main", "Qwen/Main"),
        ("draft", "Draft", "Qwen/Draft"),
    ):
        model_root = tmp_path / "model-inputs" / name
        model_root.mkdir(parents=True)
        (model_root / "config.json").write_text("{}\n", encoding="utf-8")
        (model_root / "model.safetensors").write_bytes(name.encode())
        manifest = manifest_tool.build_manifest(
            model_root,
            model=name,
            directory=directory,
        )
        manifest_paths: dict[str, str] = {}
        for source in ("canonical", "huggingface", "modelscope"):
            path = evidence / f"{name}-{source}.yaml"
            manifest_tool.write_manifest(manifest, path)
            manifest_paths[source] = path.relative_to(root).as_posix()
        models[name] = {
            "directory": directory,
            "manifests": manifest_paths,
            "sources": {
                "huggingface": {"repo": repo, "revision": "a" * 40},
                "modelscope": {"repo": repo, "revision": "b" * 40},
            },
        }

    profiles: dict[str, dict[str, object]] = {}
    for name, values in (
        ("cache-on", (100.0, 200.0, 50.0)),
        ("cache-off", (150.0, 180.0, 49.0)),
    ):
        profile_dir = root / "profiles" / name
        profile_dir.mkdir(parents=True)
        (profile_dir / "profile.yaml").write_text(
            f"schema_version: 1\nprofile: {name}\n",
            encoding="utf-8",
        )
        (profile_dir / "compose.yaml").write_text(
            "services: {}\n",
            encoding="utf-8",
        )
        result_path = evidence / f"{name}-raw.json"
        result_path.write_text(
            json.dumps(_rows(*values)) + "\n",
            encoding="utf-8",
        )
        supplemental_result_path = evidence / "cache-on-hit-raw.json"
        if name == "cache-on":
            supplemental_result_path.write_text(
                json.dumps(_rows(25.0, 800.0, 55.0, request_count=1)) + "\n",
                encoding="utf-8",
            )
        profiles[name] = {
            "profile": f"profiles/{name}/profile.yaml",
            "compose_file": f"profiles/{name}/compose.yaml",
            "workload": f"benchmark/workloads/{name}.yaml",
            "raw_results": result_path.relative_to(root).as_posix(),
            **(
                {
                    "supplemental_workload": (
                        "benchmark/workloads/cache-on-hit.yaml"
                    ),
                    "supplemental_raw_results": (
                        supplemental_result_path.relative_to(root).as_posix()
                    ),
                }
                if name == "cache-on"
                else {}
            ),
        }

    actual_hardware = {
        "accelerator": "NVIDIA GB10",
        "architecture": "aarch64",
        "cuda_version": "13.0",
        "driver": "580.00",
        "firmware_version": "96.10.00.00.01",
        "kernel": "6.8.0",
        "memory_mib": 122880,
        "os": "linux",
    }
    hardware_fingerprint = sha256(
        json.dumps(
            actual_hardware,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    _write_yaml(
        evidence / "hardware.yaml",
        {
            "schema_version": 1,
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
            "fingerprint_sha256": hardware_fingerprint,
        },
    )
    (evidence / "signature.json").write_text(
        '{"verified":true}\n',
        encoding="utf-8",
    )
    (evidence / "sbom.spdx.json").write_text(
        json.dumps(
            {
                "spdxVersion": "SPDX-2.3",
                "SPDXID": "SPDXRef-DOCUMENT",
                "name": "qwen36-runtime",
                "packages": [{"name": "sglang"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (evidence / "provenance.jsonl").write_text(
        json.dumps(
            {
                "bundle": {
                    "mediaType": (
                        "application/vnd.dev.sigstore.bundle+json;version=0.3"
                    )
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (evidence / "vulnerability-report.json").write_text(
        json.dumps(
            {
                "matches": [],
                "descriptor": {"name": "grype", "version": "0.99.0"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_yaml(
        evidence / "dflash-legal-review.yaml",
        {
            "schema_version": 1,
            "component": "Qwen3.6-35B-A3B-DFlash",
            "source_revisions": {
                "huggingface": "a" * 40,
                "modelscope": "b" * 40,
            },
            "decision": "approved-upstream-download-only",
            "redistribution_allowed": False,
            "reviewed_at": "2026-07-14",
            "reviewer": "repository legal reviewer",
        },
    )
    certification: list[str] = []
    for index in range(2):
        machine_profiles: dict[str, dict[str, str]] = {}
        machine_hardware = {
            **actual_hardware,
            "memory_mib": actual_hardware["memory_mib"] - index,
        }
        machine_fingerprint = sha256(
            json.dumps(
                machine_hardware,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        device_identity_commitment = sha256(
            f"fixture-device-{index + 1}".encode()
        ).hexdigest()
        certification_values = (
            (
                ("cache-on", (100.0, 200.0, 50.0)),
                ("cache-off", (150.0, 180.0, 49.0)),
            )
            if index == 0
            else (
                ("cache-on", (101.0, 198.0, 49.5)),
                ("cache-off", (151.0, 179.0, 48.5)),
            )
        )
        for profile, values in certification_values:
            raw_path = evidence / f"machine-{index + 1}-{profile}-raw.json"
            raw_path.write_text(
                json.dumps(
                    {
                        "core": _rows(*values),
                        "supplemental": (
                            _rows(
                                25.0,
                                800.0,
                                55.0,
                                request_count=1,
                            )
                            if profile == "cache-on"
                            else None
                        ),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            environment_path = (
                evidence / f"machine-{index + 1}-{profile}-environment.json"
            )
            environment_path.write_text(
                json.dumps(
                    {
                        "release": "v1.0.0",
                        "profile": profile,
                        "host": {
                            "strict_ok": True,
                            "os": machine_hardware["os"],
                            "architecture": machine_hardware["architecture"],
                            "kernel": machine_hardware["kernel"],
                            "docker_architecture": "aarch64",
                            "accelerator": machine_hardware["accelerator"],
                            "driver": machine_hardware["driver"],
                            "total_memory_bytes": (
                                machine_hardware["memory_mib"] * 1024 * 1024
                            ),
                            "memory_mib": machine_hardware["memory_mib"],
                            "memory_free_mib": 95367,
                            "available_memory_bytes": 100_000_000_000,
                            "temperature_c": 45,
                            "cuda_version": machine_hardware["cuda_version"],
                            "firmware_version": machine_hardware[
                                "firmware_version"
                            ],
                            "nvidia_container_runtime": True,
                            "thermal_slowdown_active": False,
                            "power_supply_attested": True,
                            "free_bytes": 200_000_000_000,
                            "hardware_fingerprint_sha256": (
                                machine_fingerprint
                            ),
                            "device_identity_commitment_sha256": (
                                device_identity_commitment
                            ),
                            "issues": [],
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            profile_path = root / f"profiles/{profile}/profile.yaml"
            compose_path = root / f"profiles/{profile}/compose.yaml"
            workload_path = root / f"benchmark/workloads/{profile}.yaml"
            machine_profiles[profile] = {
                "status": "REPRODUCED",
                "raw_results": raw_path.relative_to(root).as_posix(),
                "environment": environment_path.relative_to(root).as_posix(),
                "profile_sha256": _sha256(profile_path),
                "compose_sha256": _sha256(compose_path),
                "workload_sha256": _sha256(workload_path),
            }
        path = evidence / f"machine-{index + 1}.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "machine_id": f"machine-{index + 1}",
                    "release": "v1.0.0",
                    "image_ref": (
                        "ghcr.io/acme/qwen36@sha256:" + "e" * 64
                    ),
                    "hardware_fingerprint_sha256": machine_fingerprint,
                    "device_identity_commitment_sha256": (
                        device_identity_commitment
                    ),
                    "independent_physical_machine_attested": True,
                    "profiles": machine_profiles,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        certification.append(path.relative_to(root).as_posix())

    request = {
        "schema_version": 1,
        "state": state,
        "release": "v1.0.0",
        "git_commit": "d" * 40,
        "image": {
            "ref": "ghcr.io/acme/qwen36@sha256:" + "e" * 64,
            "cosign_identity": (
                "https://github.com/acme/qwen36/.github/workflows/"
                "candidate.yml@refs/heads/main"
            ),
            "oidc_issuer": "https://token.actions.githubusercontent.com",
            "signature_bundle": "evidence/signature.json",
        },
        "base_image": "docker.io/lmsysorg/sglang@sha256:" + "f" * 64,
        "sglang_commit": "1" * 40,
        "container_source_manifest": "container/source-manifest.txt",
        "models": models,
        "profiles": profiles,
        "hardware_fingerprint": "evidence/hardware.yaml",
        "license_files": [
            "LICENSE",
            "NOTICE",
            "docs/licenses.md",
            "docs/en/licenses.md",
            "docs/zh-CN/licenses.md",
        ],
        "supply_chain": {
            "sbom": "evidence/sbom.spdx.json",
            "provenance_bundle": "evidence/provenance.jsonl",
            "vulnerability_report": "evidence/vulnerability-report.json",
        },
        "legal_review": (
            "evidence/dflash-legal-review.yaml" if state == "final" else None
        ),
        "certification_evidence": (
            certification if state == "final" else certification[:1]
        ),
    }
    request_path = evidence / "request.yaml"
    _write_yaml(request_path, request)
    return root, request_path


def test_candidate_materialization_writes_valid_lock_and_checksums(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    output = root / ".data/candidate/v1.0.0"

    paths = tool.materialize_release(request, root, output)

    lock = load_lock(paths["lock"])
    assert lock.release == "v1.0.0"
    integrity_paths = {
        item.path for item in lock.provenance.integrity_files
    }
    assert "benchmark/runner/client.py" in integrity_paths
    assert "profiles/cache-on/compose.yaml" in integrity_paths
    assert "profiles/cache-off/profile.yaml" in integrity_paths
    assert lock.profiles["cache-on"].reference.ttft_ms == 100.0
    assert lock.profiles["cache-off"].reference.prefill_tps == 180.0
    rendered_lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    assert len(
        rendered_lock["profiles"]["cache-on"][
            "supplemental_raw_results_sha256"
        ]
    ) == 64
    assert rendered_lock["profiles"]["cache-on"][
        "supplemental_result"
    ]["ttft_ms"] == 25.0
    assert rendered_lock["provenance"]["legal_review"] is None
    assert set(rendered_lock["provenance"]["supply_chain"]) == {
        "sbom",
        "provenance_bundle",
        "vulnerability_report",
    }
    for artifact in rendered_lock["provenance"]["supply_chain"].values():
        assert len(artifact["sha256"]) == 64
        assert artifact["path"].startswith(
            ".data/candidate/v1.0.0/evidence/"
        )
    persisted = rendered_lock["provenance"]["evidence"]
    assert persisted
    assert all(
        item["path"].startswith(".data/candidate/v1.0.0/evidence/")
        for item in persisted
    )
    for model in rendered_lock["models"].values():
        assert all(
            path.startswith(".data/candidate/v1.0.0/evidence/")
            for path in model["manifest_paths"].values()
        )
    assert rendered_lock["profiles"]["cache-on"]["raw_results"].startswith(
        ".data/candidate/v1.0.0/evidence/"
    )
    certification = rendered_lock["provenance"]["certification"]
    assert len(certification) == 1
    assert certification[0]["path"].startswith(
        ".data/candidate/v1.0.0/evidence/"
    )
    for profile in certification[0]["profiles"].values():
        assert profile["raw_results"].startswith(
            ".data/candidate/v1.0.0/evidence/"
        )
        assert profile["environment"].startswith(
            ".data/candidate/v1.0.0/evidence/"
        )
    checksum_lines = paths["checksums"].read_text(encoding="utf-8").splitlines()
    assert any(
        line.endswith("  .data/candidate/v1.0.0/release-lock.yaml")
        for line in checksum_lines
    )
    for line in checksum_lines:
        _, relative = line.split("  ", 1)
        assert (root / relative).is_file(), relative


def test_candidate_materialization_accepts_one_locally_verified_manifest(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    for model in data["models"].values():
        model["manifest"] = model.pop("manifests")["canonical"]
    _write_yaml(request, data)

    paths = tool.materialize_release(
        request,
        root,
        root / "releases/v1.0.0",
    )

    lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    for model in lock["models"].values():
        assert set(model) >= {
            "directory",
            "sources",
            "files",
            "manifest_path",
            "manifest_sha256",
        }
        assert "manifest_paths" not in model
        assert "manifests" not in model
        assert (root / model["manifest_path"]).is_file()
    verifier.verify_final_release(paths["lock"], root)


@pytest.mark.parametrize("mode", ("both", "missing"))
def test_candidate_materialization_rejects_ambiguous_local_manifest_schema(
    tmp_path: Path,
    mode: str,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    model = data["models"]["main"]
    if mode == "both":
        model["manifest"] = model["manifests"]["canonical"]
    else:
        model.pop("manifests")
    _write_yaml(request, data)

    with pytest.raises(
        tool.MaterializationError,
        match="exactly one of manifest or manifests",
    ):
        tool.materialize_release(
            request,
            root,
            root / ".data/candidate/v1.0.0",
        )


def test_final_verifier_rejects_tampered_local_model_manifest(
    tmp_path: Path,
) -> None:
    materializer = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    for model in data["models"].values():
        model["manifest"] = model.pop("manifests")["canonical"]
    _write_yaml(request, data)
    paths = materializer.materialize_release(
        request,
        root,
        root / "releases/v1.0.0",
    )
    lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    manifest_path = root / lock["models"]["main"]["manifest_path"]
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["sha256"] = "0" * 64
    _write_yaml(manifest_path, manifest)

    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="hash or size mismatch",
    ):
        verifier.verify_final_release(paths["lock"], root)


def test_final_materialization_persists_all_release_evidence(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path, state="final")
    output = root / "releases/v1.0.0"

    paths = tool.materialize_release(request, root, output)

    rendered_lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    evidence = rendered_lock["provenance"]["evidence"]
    assert len(evidence) >= 10
    assert all(
        item["path"].startswith("releases/v1.0.0/evidence/")
        for item in evidence
    )
    assert rendered_lock["provenance"]["legal_review"]["path"].startswith(
        "releases/v1.0.0/evidence/"
    )
    hardware_artifact = rendered_lock["provenance"]["hardware_fingerprint"]
    assert hardware_artifact["sha256"] == _sha256(
        root / hardware_artifact["path"]
    )
    assert hardware_artifact["fingerprint_sha256"] == (
        rendered_lock["provenance"]["hardware_fingerprint_sha256"]
    )
    for machine in rendered_lock["provenance"]["certification"]:
        machine_path = root / machine["path"]
        assert machine["sha256"] == _sha256(machine_path)
        document = json.loads(machine_path.read_text(encoding="utf-8"))
        assert document["machine_id"] == machine["machine_id"]
        assert document["hardware_fingerprint_sha256"] == (
            machine["hardware_fingerprint_sha256"]
        )
        assert document["device_identity_commitment_sha256"] == (
            machine["device_identity_commitment_sha256"]
        )
        for profile_name, profile in machine["profiles"].items():
            persisted_profile = document["profiles"][profile_name]
            assert persisted_profile["raw_results"] == profile["raw_results"]
            assert persisted_profile["environment"] == profile["environment"]
            assert (root / profile["raw_results"]).is_file()
            assert (root / profile["environment"]).is_file()
    assert len(
        {
            machine["device_identity_commitment_sha256"]
            for machine in rendered_lock["provenance"]["certification"]
        }
    ) == 2
    checksums = paths["checksums"].read_text(encoding="utf-8")
    assert "evidence/sbom.spdx.json" not in checksums
    assert ".data/release/" not in checksums
    for line in checksums.splitlines():
        _, relative = line.split("  ", 1)
        assert (root / relative).is_file(), relative


def test_final_release_verifier_recomputes_semantic_gates(
    tmp_path: Path,
) -> None:
    materializer = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    output = root / "releases/v1.0.0"
    paths = materializer.materialize_release(request, root, output)

    verifier.verify_final_release(paths["lock"], root)

    original = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    tampered = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    tampered["provenance"]["legal_review"] = None
    _write_yaml(paths["lock"], tampered)
    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="legal review",
    ):
        verifier.verify_final_release(paths["lock"], root)

    tampered = original
    tampered["provenance"]["certification"] = [{}, {}]
    _write_yaml(paths["lock"], tampered)
    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="certification",
    ):
        verifier.verify_final_release(paths["lock"], root)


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
def test_final_release_verifier_rejects_rows_outside_locked_workload_coverage(
    tmp_path: Path,
    mutate: object,
) -> None:
    materializer = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    paths = materializer.materialize_release(
        request,
        root,
        root / "releases/v1.0.0",
    )
    lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    profile = lock["profiles"]["cache-on"]
    old_relative = profile["raw_results"]
    old_path = root / old_relative
    document = json.loads(old_path.read_text(encoding="utf-8"))
    rows = document["core"] if isinstance(document, dict) else document
    assert isinstance(rows, list)
    assert callable(mutate)
    content = (
        json.dumps(mutate(rows), sort_keys=True, indent=2) + "\n"
    ).encode()
    digest = sha256(content).hexdigest()
    basename = old_path.name.split("-", 1)[1]
    new_path = old_path.with_name(f"{digest}-{basename}")
    old_path.unlink()
    new_path.write_bytes(content)
    new_relative = new_path.relative_to(root).as_posix()
    profile["raw_results"] = new_relative
    profile["raw_results_sha256"] = digest
    evidence_entry = next(
        item
        for item in lock["provenance"]["evidence"]
        if item["path"] == old_relative
    )
    evidence_entry.update(
        {"path": new_relative, "sha256": digest, "size": len(content)}
    )
    _write_yaml(paths["lock"], lock)

    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="workload coverage",
    ):
        verifier.verify_final_release(paths["lock"], root)


@pytest.mark.parametrize("mutation", ("missing", "malformed"))
def test_final_release_verifier_rejects_invalid_certification_supplemental(
    tmp_path: Path,
    mutation: str,
) -> None:
    materializer = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    paths = materializer.materialize_release(
        request,
        root,
        root / "releases/v1.0.0",
    )
    lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    machine = lock["provenance"]["certification"][0]
    profile = machine["profiles"]["cache-on"]
    old_raw_relative = profile["raw_results"]
    old_raw_path = root / old_raw_relative
    raw = json.loads(old_raw_path.read_text(encoding="utf-8"))
    if mutation == "missing":
        raw.pop("supplemental")
    else:
        raw["supplemental"] = {"round": 1}
    raw_content = (json.dumps(raw, sort_keys=True, indent=2) + "\n").encode()
    raw_digest = sha256(raw_content).hexdigest()
    raw_basename = old_raw_path.name.split("-", 1)[1]
    raw_path = old_raw_path.with_name(f"{raw_digest}-{raw_basename}")
    old_raw_path.unlink()
    raw_path.write_bytes(raw_content)
    raw_relative = raw_path.relative_to(root).as_posix()
    profile.update({"raw_results": raw_relative, "raw_results_sha256": raw_digest})
    raw_evidence = next(
        item
        for item in lock["provenance"]["evidence"]
        if item["path"] == old_raw_relative
    )
    raw_evidence.update(
        {"path": raw_relative, "sha256": raw_digest, "size": len(raw_content)}
    )

    old_machine_relative = machine["path"]
    old_machine_path = root / old_machine_relative
    document = json.loads(old_machine_path.read_text(encoding="utf-8"))
    document["profiles"] = machine["profiles"]
    machine_content = (
        json.dumps(document, sort_keys=True, indent=2) + "\n"
    ).encode()
    machine_digest = sha256(machine_content).hexdigest()
    machine_basename = old_machine_path.name.split("-", 1)[1]
    machine_path = old_machine_path.with_name(
        f"{machine_digest}-{machine_basename}"
    )
    old_machine_path.unlink()
    machine_path.write_bytes(machine_content)
    machine_relative = machine_path.relative_to(root).as_posix()
    machine.update({"path": machine_relative, "sha256": machine_digest})
    machine_evidence = next(
        item
        for item in lock["provenance"]["evidence"]
        if item["path"] == old_machine_relative
    )
    machine_evidence.update(
        {
            "path": machine_relative,
            "sha256": machine_digest,
            "size": len(machine_content),
        }
    )
    _write_yaml(paths["lock"], lock)

    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="supplemental",
    ):
        verifier.verify_final_release(paths["lock"], root)


def test_final_release_verifier_rejects_high_cv_certification_supplemental(
    tmp_path: Path,
) -> None:
    materializer = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    paths = materializer.materialize_release(
        request,
        root,
        root / "releases/v1.0.0",
    )
    lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    machine = lock["provenance"]["certification"][0]
    profile = machine["profiles"]["cache-on"]
    old_raw_relative = profile["raw_results"]
    old_raw_path = root / old_raw_relative
    raw = json.loads(old_raw_path.read_text(encoding="utf-8"))
    supplemental = raw["supplemental"]
    assert isinstance(supplemental, list)
    for row, value in zip(supplemental, (20.0, 25.0, 30.0), strict=True):
        row.update(
            {
                "ttft_ms": value,
                "prefill_tps": value * 32,
                "decode_tps": value * 2.2,
            }
        )
    raw_content = (json.dumps(raw, sort_keys=True, indent=2) + "\n").encode()
    raw_digest = sha256(raw_content).hexdigest()
    raw_path = old_raw_path.with_name(
        f"{raw_digest}-{old_raw_path.name.split('-', 1)[1]}"
    )
    old_raw_path.unlink()
    raw_path.write_bytes(raw_content)
    raw_relative = raw_path.relative_to(root).as_posix()
    profile.update({"raw_results": raw_relative, "raw_results_sha256": raw_digest})
    next(
        item
        for item in lock["provenance"]["evidence"]
        if item["path"] == old_raw_relative
    ).update({"path": raw_relative, "sha256": raw_digest, "size": len(raw_content)})

    old_machine_relative = machine["path"]
    old_machine_path = root / old_machine_relative
    document = json.loads(old_machine_path.read_text(encoding="utf-8"))
    document["profiles"] = machine["profiles"]
    machine_content = (
        json.dumps(document, sort_keys=True, indent=2) + "\n"
    ).encode()
    machine_digest = sha256(machine_content).hexdigest()
    machine_path = old_machine_path.with_name(
        f"{machine_digest}-{old_machine_path.name.split('-', 1)[1]}"
    )
    old_machine_path.unlink()
    machine_path.write_bytes(machine_content)
    machine_relative = machine_path.relative_to(root).as_posix()
    machine.update({"path": machine_relative, "sha256": machine_digest})
    next(
        item
        for item in lock["provenance"]["evidence"]
        if item["path"] == old_machine_relative
    ).update(
        {
            "path": machine_relative,
            "sha256": machine_digest,
            "size": len(machine_content),
        }
    )
    _write_yaml(paths["lock"], lock)

    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="supplemental",
    ):
        verifier.verify_final_release(paths["lock"], root)


def test_final_release_verifier_rejects_fully_rehashed_false_certification(
    tmp_path: Path,
) -> None:
    materializer = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    paths = materializer.materialize_release(
        request,
        root,
        root / "releases/v1.0.0",
    )
    lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    provenance = lock["provenance"]
    machine = provenance["certification"][0]
    old_relative = machine["path"]
    old_path = root / old_relative
    document = json.loads(old_path.read_text(encoding="utf-8"))
    machine["profiles"]["cache-on"]["status"] = "NOT_REPRODUCED"
    document["profiles"] = machine["profiles"]
    content = (
        json.dumps(document, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    digest = sha256(content).hexdigest()
    basename = old_path.name.split("-", 1)[1]
    new_path = old_path.with_name(f"{digest}-{basename}")
    old_path.unlink()
    new_path.write_bytes(content)
    new_relative = new_path.relative_to(root).as_posix()
    machine["path"] = new_relative
    machine["sha256"] = digest
    evidence_entry = next(
        item for item in provenance["evidence"] if item["path"] == old_relative
    )
    evidence_entry.update(
        {"path": new_relative, "sha256": digest, "size": len(content)}
    )
    _write_yaml(paths["lock"], lock)

    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="not REPRODUCED",
    ):
        verifier.verify_final_release(paths["lock"], root)


def test_final_release_verifier_requires_distinct_device_identities(
    tmp_path: Path,
) -> None:
    materializer = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    paths = materializer.materialize_release(
        request,
        root,
        root / "releases/v1.0.0",
    )
    lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    machines = lock["provenance"]["certification"]
    machines[1]["device_identity_commitment_sha256"] = machines[0][
        "device_identity_commitment_sha256"
    ]
    _write_yaml(paths["lock"], lock)

    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="distinct device identities",
    ):
        verifier.verify_final_release(paths["lock"], root)


def test_final_release_verifier_requires_reference_machine_fingerprint(
    tmp_path: Path,
) -> None:
    materializer = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    paths = materializer.materialize_release(
        request,
        root,
        root / "releases/v1.0.0",
    )
    lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    provenance = lock["provenance"]
    artifact = provenance["hardware_fingerprint"]
    old_relative = artifact["path"]
    old_path = root / old_relative
    document = yaml.safe_load(old_path.read_text(encoding="utf-8"))
    replacement = "f" * 64
    document["fingerprint_sha256"] = replacement
    content = yaml.safe_dump(document, sort_keys=False).encode("utf-8")
    digest = sha256(content).hexdigest()
    basename = old_path.name.split("-", 1)[1]
    new_path = old_path.with_name(f"{digest}-{basename}")
    old_path.unlink()
    new_path.write_bytes(content)
    new_relative = new_path.relative_to(root).as_posix()
    provenance["hardware_fingerprint_sha256"] = replacement
    artifact.update(
        {
            "path": new_relative,
            "sha256": digest,
            "fingerprint_sha256": replacement,
        }
    )
    evidence_entry = next(
        item for item in provenance["evidence"] if item["path"] == old_relative
    )
    evidence_entry.update(
        {"path": new_relative, "sha256": digest, "size": len(content)}
    )
    _write_yaml(paths["lock"], lock)

    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="reference hardware fingerprint",
    ):
        verifier.verify_final_release(paths["lock"], root)


def test_final_release_verifier_rejects_weakened_hardware_lock(
    tmp_path: Path,
) -> None:
    materializer = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    paths = materializer.materialize_release(
        request,
        root,
        root / "releases/v1.0.0",
    )
    lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    lock["hardware"]["minimum_available_memory_bytes"] = 1
    _write_yaml(paths["lock"], lock)

    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="core validation",
    ):
        verifier.verify_final_release(paths["lock"], root)


def test_final_release_verifier_rejects_control_characters_in_paths(
    tmp_path: Path,
) -> None:
    materializer = load_tool("materialize_release")
    verifier = load_tool("verify_final_release")
    root, request = make_request(tmp_path, state="final")
    paths = materializer.materialize_release(
        request,
        root,
        root / "releases/v1.0.0",
    )
    lock = yaml.safe_load(paths["lock"].read_text(encoding="utf-8"))
    provenance = lock["provenance"]
    signature = provenance["signature_bundle"]
    old_relative = signature["path"]
    old_path = root / old_relative
    new_path = old_path.with_name(old_path.name + "\ninjected=value")
    old_path.rename(new_path)
    new_relative = new_path.relative_to(root).as_posix()
    signature["path"] = new_relative
    next(
        item for item in provenance["evidence"] if item["path"] == old_relative
    )["path"] = new_relative
    _write_yaml(paths["lock"], lock)

    with pytest.raises(
        verifier.FinalReleaseVerificationError,
        match="control character",
    ):
        verifier.verify_final_release(paths["lock"], root)


def test_materialization_rejects_untrusted_strict_host_boolean(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path, state="final")
    request_data = yaml.safe_load(request.read_text(encoding="utf-8"))
    certification_path = root / request_data["certification_evidence"][0]
    certification = json.loads(certification_path.read_text(encoding="utf-8"))
    environment_path = root / certification["profiles"]["cache-on"][
        "environment"
    ]
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    environment["host"]["os"] = "darwin"
    environment["host"]["architecture"] = "x86_64"
    environment["host"]["accelerator"] = "CPU only"
    environment_path.write_text(
        json.dumps(environment) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        tool.MaterializationError,
        match="host environment",
    ):
        tool.materialize_release(
            request,
            root,
            root / "releases/v1.0.0",
        )


def test_materialization_requires_reference_machine_fingerprint(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path, state="final")
    request_data = yaml.safe_load(request.read_text(encoding="utf-8"))
    hardware_path = root / request_data["hardware_fingerprint"]
    hardware = yaml.safe_load(hardware_path.read_text(encoding="utf-8"))
    hardware["fingerprint_sha256"] = "f" * 64
    _write_yaml(hardware_path, hardware)

    with pytest.raises(
        tool.MaterializationError,
        match="reference hardware fingerprint",
    ):
        tool.materialize_release(
            request,
            root,
            root / "releases/v1.0.0",
        )


def test_materialization_rejects_broad_accelerator_pattern(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    request_data = yaml.safe_load(request.read_text(encoding="utf-8"))
    hardware_path = root / request_data["hardware_fingerprint"]
    hardware = yaml.safe_load(hardware_path.read_text(encoding="utf-8"))
    hardware["accelerator_pattern"] = ".*"
    _write_yaml(hardware_path, hardware)

    with pytest.raises(tool.MaterializationError, match="exact GB10"):
        tool.materialize_release(
            request,
            root,
            root / ".data/broad-accelerator",
        )


def test_materialization_rejects_weakened_strict_hardware_contract(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    request_data = yaml.safe_load(request.read_text(encoding="utf-8"))
    hardware_path = root / request_data["hardware_fingerprint"]
    hardware = yaml.safe_load(hardware_path.read_text(encoding="utf-8"))
    hardware["driver_pattern"] = ".*"
    hardware["minimum_memory_mib"] = 1
    _write_yaml(hardware_path, hardware)

    with pytest.raises(tool.MaterializationError, match="strict GB10"):
        tool.materialize_release(
            request,
            root,
            root / ".data/weakened-hardware",
        )


def test_materialization_requires_distinct_attested_device_identities(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path, state="final")
    request_data = yaml.safe_load(request.read_text(encoding="utf-8"))
    first_path, second_path = (
        root / value for value in request_data["certification_evidence"]
    )
    first = json.loads(first_path.read_text(encoding="utf-8"))
    second = json.loads(second_path.read_text(encoding="utf-8"))
    commitment = first["device_identity_commitment_sha256"]
    second["device_identity_commitment_sha256"] = commitment
    for profile in ("cache-on", "cache-off"):
        environment_path = root / second["profiles"][profile]["environment"]
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        environment["host"][
            "device_identity_commitment_sha256"
        ] = commitment
        environment_path.write_text(
            json.dumps(environment) + "\n",
            encoding="utf-8",
        )
    second_path.write_text(json.dumps(second) + "\n", encoding="utf-8")

    with pytest.raises(
        tool.MaterializationError,
        match="distinct device identities",
    ):
        tool.materialize_release(
            request,
            root,
            root / "releases/v1.0.0",
        )

    second["device_identity_commitment_sha256"] = sha256(b"restored").hexdigest()
    second["independent_physical_machine_attested"] = False
    for profile in ("cache-on", "cache-off"):
        environment_path = root / second["profiles"][profile]["environment"]
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        environment["host"][
            "device_identity_commitment_sha256"
        ] = second["device_identity_commitment_sha256"]
        environment_path.write_text(
            json.dumps(environment) + "\n",
            encoding="utf-8",
        )
    second_path.write_text(json.dumps(second) + "\n", encoding="utf-8")

    with pytest.raises(
        tool.MaterializationError,
        match="physical machine attestation",
    ):
        tool.materialize_release(
            request,
            root,
            root / "releases/v1.0.0",
        )


def test_materialization_rejects_missing_or_malformed_supply_chain(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    data["supply_chain"].pop("provenance_bundle")
    _write_yaml(request, data)

    with pytest.raises(tool.MaterializationError, match="supply_chain"):
        tool.materialize_release(request, root, root / ".data/missing-supply-chain")

    data["supply_chain"]["provenance_bundle"] = "evidence/provenance.jsonl"
    sbom_path = root / data["supply_chain"]["sbom"]
    sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
    sbom["spdxVersion"] = "not-spdx"
    sbom_path.write_text(json.dumps(sbom) + "\n", encoding="utf-8")
    _write_yaml(request, data)
    with pytest.raises(tool.MaterializationError, match="SPDX"):
        tool.materialize_release(request, root, root / ".data/malformed-sbom")


def test_materialization_accepts_public_package_versions_that_look_like_ips(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    sbom_path = root / data["supply_chain"]["sbom"]
    sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
    curand_version = "10" + ".4.0.35"
    passwd_name = "base-" + "passwd"
    sbom["packages"] = [
        {
            "name": "nvidia-curand",
            "versionInfo": curand_version,
            "sourceInfo": (
                "installed package manifest: "
                f"nvidia_curand-{curand_version}.dist-info/METADATA"
            ),
            "externalRefs": [
                {
                    "referenceType": "purl",
                    "referenceLocator": (
                        f"pkg:pypi/nvidia-curand@{curand_version}"
                    ),
                }
            ],
        },
        {
            "name": passwd_name,
            "versionInfo": "3.6.3build1",
            "externalRefs": [
                {
                    "referenceType": "cpe23Type",
                    "referenceLocator": (
                        f"cpe:2.3:a:{passwd_name}:{passwd_name}:"
                        f"3.6.3build1:*:*:*:*:*:*:*"
                    ),
                }
            ],
        }
    ]
    sbom["files"] = [
        {
            "fileName": (
                "usr/local/lib/python3.12/dist-packages/"
                f"nvidia_curand-{curand_version}.dist-info/METADATA"
            )
        }
    ]
    sbom_path.write_text(json.dumps(sbom) + "\n", encoding="utf-8")
    vulnerability_path = root / data["supply_chain"]["vulnerability_report"]
    vulnerability = json.loads(
        vulnerability_path.read_text(encoding="utf-8")
    )
    vulnerability["ignoredMatches"] = [
        {
            "relatedVulnerabilities": [
                {
                    "description": (
                        "Public upstream advisory example uses "
                        + "192"
                        + ".168.2.1 and /"
                        + "home/tester/reproducer."
                    )
                }
            ]
        }
    ]
    vulnerability_path.write_text(
        json.dumps(vulnerability) + "\n",
        encoding="utf-8",
    )

    tool.materialize_release(request, root, root / ".data/version-like-ip")


def test_materialization_still_rejects_private_ip_in_sbom_free_text(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    sbom_path = root / data["supply_chain"]["sbom"]
    sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
    sbom["documentComment"] = "built on internal host " + "10" + ".20.30.40"
    sbom_path.write_text(json.dumps(sbom) + "\n", encoding="utf-8")

    with pytest.raises(tool.MaterializationError, match="private IPv4"):
        tool.materialize_release(request, root, root / ".data/private-sbom")


def test_materialization_rejects_private_repository_matching_package_version(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    sbom_path = root / data["supply_chain"]["sbom"]
    sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
    curand_version = "10" + ".4.0.35"
    sbom["packages"] = [
        {
            "name": "nvidia-curand",
            "versionInfo": curand_version,
            "externalRefs": [
                {
                    "referenceType": "purl",
                    "referenceLocator": (
                        f"pkg:pypi/nvidia-curand@{curand_version}"
                        f"?repository_url=http://{curand_version}/simple"
                    ),
                }
            ],
        }
    ]
    sbom_path.write_text(json.dumps(sbom) + "\n", encoding="utf-8")

    with pytest.raises(tool.MaterializationError, match="private IPv4"):
        tool.materialize_release(request, root, root / ".data/private-repo")


@pytest.mark.parametrize(
    "locator",
    [
        "pkg:pypi/" + "password" + "=actualsecret",
        "cpe:2.3:a:vendor:" + "password" + "=actualsecret:1:*:*:*:*:*:*:*",
    ],
)
def test_materialization_rejects_password_assignment_in_package_locator(
    tmp_path: Path,
    locator: str,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    sbom_path = root / data["supply_chain"]["sbom"]
    sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
    sbom["packages"] = [
        {
            "name": "example",
            "versionInfo": "1.0",
            "externalRefs": [
                {
                    "referenceType": "purl",
                    "referenceLocator": locator,
                }
            ],
        }
    ]
    sbom_path.write_text(json.dumps(sbom) + "\n", encoding="utf-8")

    with pytest.raises(tool.MaterializationError, match="password assignment"):
        tool.materialize_release(request, root, root / ".data/password-locator")


def test_materialization_rejects_private_ip_in_non_advisory_description(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    vulnerability_path = root / data["supply_chain"]["vulnerability_report"]
    vulnerability = json.loads(
        vulnerability_path.read_text(encoding="utf-8")
    )
    vulnerability["metadata"] = {
        "relatedVulnerabilities": [
            {
                "description": (
                    "copied from internal host " + "172" + ".16.20.30"
                )
            }
        ]
    }
    vulnerability_path.write_text(
        json.dumps(vulnerability) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(tool.MaterializationError, match="private IPv4"):
        tool.materialize_release(
            request,
            root,
            root / ".data/non-advisory-description",
        )


def test_materialization_rejects_access_token_in_advisory_description(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    vulnerability_path = root / data["supply_chain"]["vulnerability_report"]
    vulnerability = json.loads(
        vulnerability_path.read_text(encoding="utf-8")
    )
    vulnerability["ignoredMatches"] = [
        {
            "relatedVulnerabilities": [
                {
                    "description": (
                        "leaked token: "
                        + "ghp"
                        + "_012345678901234567890123456789"
                    )
                }
            ]
        }
    ]
    vulnerability_path.write_text(
        json.dumps(vulnerability) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(tool.MaterializationError, match="access token"):
        tool.materialize_release(request, root, root / ".data/token-advisory")


def test_materialization_requires_cache_hit_result_evidence(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    data["profiles"]["cache-on"].pop("supplemental_raw_results")
    _write_yaml(request, data)

    with pytest.raises(tool.MaterializationError, match="supplemental_raw_results"):
        tool.materialize_release(request, root, root / ".data/missing-cache-hit")


def test_materialization_rejects_high_or_critical_vulnerabilities(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    report_path = root / data["supply_chain"]["vulnerability_report"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["matches"] = [
        {"vulnerability": {"id": "CVE-TEST", "severity": "Critical"}}
    ]
    report_path.write_text(json.dumps(report) + "\n", encoding="utf-8")

    with pytest.raises(tool.MaterializationError, match="High/Critical"):
        tool.materialize_release(request, root, root / ".data/vulnerable")


def test_final_materialization_requires_matching_legal_review(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path, state="final")
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    data["legal_review"] = None
    _write_yaml(request, data)

    with pytest.raises(tool.MaterializationError, match="legal review"):
        tool.materialize_release(request, root, root / "releases/v1.0.0")

    data["legal_review"] = "evidence/dflash-legal-review.yaml"
    review_path = root / data["legal_review"]
    review = yaml.safe_load(review_path.read_text(encoding="utf-8"))
    review["source_revisions"]["huggingface"] = "9" * 40
    _write_yaml(review_path, review)
    _write_yaml(request, data)
    with pytest.raises(tool.MaterializationError, match="revision"):
        tool.materialize_release(request, root, root / "releases/v1.0.0")


@pytest.mark.parametrize(
    "missing",
    (
        "docs/licenses.md",
        "docs/en/licenses.md",
        "docs/zh-CN/licenses.md",
    ),
)
def test_materialization_requires_complete_bilingual_license_inventory(
    tmp_path: Path,
    missing: str,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    data["license_files"].remove(missing)
    _write_yaml(request, data)

    with pytest.raises(tool.MaterializationError, match=re.escape(missing)):
        tool.materialize_release(request, root, root / ".data/licenses")


def test_materialization_rejects_two_source_model_mismatch(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    request_data = yaml.safe_load(request.read_text(encoding="utf-8"))
    modelscope_path = root / request_data["models"]["main"]["manifests"]["modelscope"]
    manifest = yaml.safe_load(modelscope_path.read_text(encoding="utf-8"))
    manifest["files"][1]["sha256"] = "0" * 64
    _write_yaml(modelscope_path, manifest)

    with pytest.raises(tool.MaterializationError, match="model.safetensors"):
        tool.materialize_release(request, root, root / ".data/candidate")


def test_final_materialization_requires_two_distinct_successful_machines(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path, state="final")
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    data["certification_evidence"] = data["certification_evidence"][:1]
    _write_yaml(request, data)

    with pytest.raises(tool.MaterializationError, match="two distinct"):
        tool.materialize_release(request, root, root / "releases/v1.0.0")


def test_final_certification_recomputes_raw_metrics_and_binds_image(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path, state="final")
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    evidence_path = root / data["certification_evidence"][1]
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    raw_path = root / evidence["profiles"]["cache-off"]["raw_results"]
    raw_path.write_text(
        json.dumps({"core": _rows(150.0, 100.0, 20.0)}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(tool.MaterializationError, match="did not reproduce"):
        tool.materialize_release(request, root, root / "releases/v1.0.0")

    raw_path.write_text(
        json.dumps({"core": _rows(150.0, 180.0, 49.0)}) + "\n",
        encoding="utf-8",
    )
    evidence["image_ref"] = "ghcr.io/acme/other@sha256:" + "9" * 64
    evidence_path.write_text(json.dumps(evidence) + "\n", encoding="utf-8")
    with pytest.raises(tool.MaterializationError, match="image digest"):
        tool.materialize_release(request, root, root / "releases/v1.0.0")


def test_materialization_rejects_invalid_run_and_missing_signature(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    result_path = root / data["profiles"]["cache-on"]["raw_results"]
    rows = _rows(100.0, 200.0, 50.0)
    rows[2]["ttft_ms"] = 200.0
    result_path.write_text(json.dumps(rows) + "\n", encoding="utf-8")

    with pytest.raises(tool.MaterializationError, match="INVALID_RUN"):
        tool.materialize_release(request, root, root / ".data/invalid")

    result_path.write_text(
        json.dumps(_rows(100.0, 200.0, 50.0)) + "\n",
        encoding="utf-8",
    )
    data["image"]["signature_bundle"] = ""
    _write_yaml(request, data)
    with pytest.raises(tool.MaterializationError, match="signature"):
        tool.materialize_release(request, root, root / ".data/unsigned")


@pytest.mark.parametrize(
    "rows",
    (
        pytest.param(
            lambda valid: [valid[0], valid[0], *valid[2:]],
            id="duplicate-and-missing-request",
        ),
        pytest.param(
            lambda valid: [
                *valid,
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
def test_materialization_rejects_raw_rows_outside_locked_workload_coverage(
    tmp_path: Path,
    rows: object,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    request_data = yaml.safe_load(request.read_text(encoding="utf-8"))
    raw_path = root / request_data["profiles"]["cache-on"]["raw_results"]
    assert callable(rows)
    raw_path.write_text(
        json.dumps(rows(_rows(100.0, 200.0, 50.0))) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(tool.MaterializationError, match="workload coverage"):
        tool.materialize_release(request, root, root / ".data/coverage")


@pytest.mark.parametrize(
    "mutation",
    ("extra-request", "boolean-request"),
)
def test_materialization_rejects_invalid_certification_supplemental_coverage(
    tmp_path: Path,
    mutation: str,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path, state="final")
    request_data = yaml.safe_load(request.read_text(encoding="utf-8"))
    evidence_path = root / request_data["certification_evidence"][0]
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    raw_path = root / evidence["profiles"]["cache-on"]["raw_results"]
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    supplemental = raw["supplemental"]
    assert isinstance(supplemental, list)
    if mutation == "extra-request":
        supplemental.append(
            {
                "round": 1,
                "request": 1,
                "ttft_ms": 25.0,
                "prefill_tps": 800.0,
                "decode_tps": 55.0,
            }
        )
    else:
        supplemental[0]["request"] = True
    raw_path.write_text(json.dumps(raw) + "\n", encoding="utf-8")

    with pytest.raises(tool.MaterializationError, match="supplemental"):
        tool.materialize_release(request, root, root / "releases/v1.0.0")


def test_materialization_rejects_out_of_tolerance_certification_supplemental(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path, state="final")
    request_data = yaml.safe_load(request.read_text(encoding="utf-8"))
    evidence_path = root / request_data["certification_evidence"][0]
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    raw_path = root / evidence["profiles"]["cache-on"]["raw_results"]
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    supplemental = raw["supplemental"]
    assert isinstance(supplemental, list)
    for row in supplemental:
        row.update(
            {
                "ttft_ms": 100.0,
                "prefill_tps": 100.0,
                "decode_tps": 10.0,
            }
        )
    raw_path.write_text(json.dumps(raw) + "\n", encoding="utf-8")

    with pytest.raises(tool.MaterializationError, match="supplemental"):
        tool.materialize_release(request, root, root / "releases/v1.0.0")


@pytest.mark.parametrize(
    ("tool_name", "error_name"),
    (
        ("materialize_release", "MaterializationError"),
        ("verify_final_release", "FinalReleaseVerificationError"),
    ),
)
def test_locked_workload_loader_rejects_mismatched_bytes(
    tmp_path: Path,
    tool_name: str,
    error_name: str,
) -> None:
    tool = load_tool(tool_name)
    root = tmp_path / "repo"
    root.mkdir()
    (root / "workload.yaml").write_text(
        "requests:\n  - prompt: locked\n",
        encoding="utf-8",
    )
    error = getattr(tool, error_name)

    with pytest.raises(error, match="hash mismatch"):
        tool._load_locked_yaml(
            root,
            "workload.yaml",
            "0" * 64,
            "locked workload",
        )


def test_materialization_rejects_non_candidate_signing_identity(
    tmp_path: Path,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    data["image"]["cosign_identity"] = (
        "https://github.com/acme/qwen36/.github/workflows/"
        "release.yml@refs/tags/v1.0.0"
    )
    _write_yaml(request, data)

    with pytest.raises(tool.MaterializationError, match="candidate workflow"):
        tool.materialize_release(request, root, root / ".data/wrong-signer")
