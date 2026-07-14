from __future__ import annotations

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def valid_lock(tmp_path: Path) -> Path:
    sha = "a" * 64
    revision = "b" * 40
    data = {
        "schema_version": 1,
        "release": "v1.0.0-test",
        "provenance": {
            "git_commit": revision,
            "integrity": {
                "files": [
                    {
                        "path": "benchmark/runner/client.py",
                        "sha256": sha,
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
                "files": [{"path": "config.json", "size": 3, "sha256": sha}],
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
        "profiles": {
            name: {
                "image": {
                    "ref": f"ghcr.io/acme/qwen36@sha256:{sha}",
                    "cosign_identity": (
                        "https://github.com/acme/qwen36/.github/workflows/"
                        "candidate.yml@refs/heads/main"
                    ),
                    "oidc_issuer": "https://token.actions.githubusercontent.com",
                },
                "compose_file": f"profiles/{name}/compose.yaml",
                "health_url": "http://127.0.0.1:30000/health",
                "workload": f"benchmark/workloads/{name}.yaml",
                "workload_sha256": sha,
                **(
                    {
                        "supplemental_workload": (
                            "benchmark/workloads/cache-on-hit.yaml"
                        ),
                        "supplemental_workload_sha256": sha,
                    }
                    if name == "cache-on"
                    else {}
                ),
                "reference": {
                    "ttft_ms": 100.0,
                    "prefill_tps": 200.0,
                    "decode_tps": 50.0,
                },
                "tolerance": 0.05,
                "cv_limit": 0.03,
            }
            for name in ("cache-on", "cache-off")
        },
    }
    path = tmp_path / "release-lock.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path
