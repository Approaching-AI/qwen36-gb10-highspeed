from __future__ import annotations

import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile

import pytest


def load_importer():
    path = Path("tools/import_legacy_evidence.py")
    spec = importlib.util.spec_from_file_location("legacy_importer", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def server_arguments(*, cache_enabled: bool) -> list[str]:
    arguments = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        "/srv/models/main",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--served-model-name",
        "qwen-test",
        "--mem-fraction-static",
        "0.80" if cache_enabled else "0.75",
        "--chunked-prefill-size",
        "32768",
        "--max-prefill-tokens",
        "32768",
        "--attention-backend",
        "flashinfer",
    ]
    if not cache_enabled:
        arguments.append("--disable-radix-cache")
    arguments += [
        "--speculative-algorithm",
        "DFLASH",
        "--speculative-draft-model-path",
        "/srv/models/draft",
        "--speculative-num-draft-tokens",
        "12",
        "--speculative-dflash-block-size",
        "12",
        "--speculative-draft-attention-backend",
        "flashinfer",
        "--speculative-draft-window-size",
        "8192",
        "--prefill-attention-backend",
        "flashinfer",
        "--decode-attention-backend",
        "flashinfer",
        "--mamba-scheduler-strategy",
        "extra_buffer" if cache_enabled else "no_buffer",
        "--cuda-graph-bs",
        "1",
        "2",
        "4",
    ]
    return arguments


def write_inspect(
    path: Path,
    *,
    cache_enabled: bool,
    include_private_values: bool = True,
) -> None:
    private_ip = "192" + ".168.50.7"
    environment = [
        "SGLANG_ENABLE_SPEC_V2=1",
        "TRITON_KERNELS_MATMUL_OGS_W2_FUSED_REDUCE=1",
        "PYTHONPATH=/srv/sglang/python",
        "HOST_IP=" + private_ip,
    ]
    if not include_private_values:
        environment = environment[:2]
    payload = [
        {
            "Image": "sha256:" + "a" * 64,
            "Config": {
                "Cmd": server_arguments(cache_enabled=cache_enabled),
                "Entrypoint": ["/opt/nvidia/nvidia_entrypoint.sh"],
                "Env": environment,
            },
            "HostConfig": {
                "Binds": [
                    "/srv/models/main:/srv/models/main:ro",
                    "/srv/models/draft:/srv/models/draft:ro",
                ],
                "NetworkMode": "bridge",
                "DeviceRequests": [{"Capabilities": [["gpu"]]}],
            },
            "NetworkSettings": {"IPAddress": private_ip},
        }
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_inspect_import_normalizes_paths_and_drops_private_env(
    tmp_path: Path,
) -> None:
    importer = load_importer()
    inspect_path = tmp_path / "inspect.json"
    write_inspect(inspect_path, cache_enabled=True)

    profile = importer.sanitize_inspect(inspect_path, "cache-on")
    rendered = json.dumps(profile, sort_keys=True)

    assert "/models/main" in profile["arguments"]
    assert "/models/draft" in profile["arguments"]
    assert profile["environment"] == {
        "SGLANG_ENABLE_SPEC_V2": "1",
        "TRITON_KERNELS_MATMUL_OGS_W2_FUSED_REDUCE": "1",
    }
    assert "PYTHONPATH" not in rendered
    assert "192" + ".168" not in rendered
    assert "/srv/models" not in rendered


def test_inspect_import_rejects_unproven_required_flag(
    tmp_path: Path,
) -> None:
    importer = load_importer()
    inspect_path = tmp_path / "inspect.json"
    write_inspect(inspect_path, cache_enabled=False)
    payload = json.loads(inspect_path.read_text(encoding="utf-8"))
    arguments = payload[0]["Config"]["Cmd"]
    arguments[arguments.index("--speculative-dflash-block-size") + 1] = "16"
    inspect_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="block size"):
        importer.sanitize_inspect(inspect_path, "cache-off")


def add_archive_member(
    archive: tarfile.TarFile,
    name: str,
    value: bytes,
) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(value)
    archive.addfile(info, BytesIO(value))


def test_import_emits_identical_core_workloads_and_sanitized_evidence(
    tmp_path: Path,
) -> None:
    importer = load_importer()
    cache_on_inspect = tmp_path / "cache-on.inspect.json"
    cache_off_inspect = tmp_path / "cache-off.inspect.json"
    write_inspect(cache_on_inspect, cache_enabled=True)
    write_inspect(cache_off_inspect, cache_enabled=False)

    prompts = [
        {
            "kind": "single",
            "concurrency": 1,
            "request_index": 0,
            "target_prompt_tokens": target,
            "token_ids": list(range(target)),
            "token_ids_sha256": character * 64,
        }
        for target, character in ((4, "a"), (8, "b"), (12, "c"))
    ]
    prompt_bytes = b"".join(
        json.dumps(row, separators=(",", ":")).encode() + b"\n"
        for row in prompts
    )
    from hashlib import sha256

    metadata = {
        "single_targets": [8, 12],
        "single_output_tokens": 2,
        "sampling": {
            "temperature": 0,
            "ignore_eos": True,
            "min_tokens_equals_max_tokens": True,
            "streaming_enabled": True,
            "extra_body": {},
        },
        "prompt_manifest_sha256": sha256(prompt_bytes).hexdigest(),
    }
    request_rows = [
        {
            "target_prompt_tokens": target,
            "max_output_tokens": 2,
            "completion_tokens": 2,
            "ttft_s": 1.0,
            "prefill_tok_s": 10.0,
            "decode_tok_s": 2.0,
            "prompt_token_ids_sha256": character * 64,
            "error": None,
            "usage": {"prompt_tokens_details": {"cached_tokens": 0}},
        }
        for target, character in ((8, "b"), (12, "c"))
    ]
    requests_bytes = b"".join(
        json.dumps(row).encode() + b"\n" for row in request_rows
    )
    archive_path = tmp_path / "legacy.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for profile in ("cache-on", "cache-off"):
            add_archive_member(
                archive,
                f"{profile}/run1/metadata.json",
                json.dumps(metadata).encode(),
            )
            add_archive_member(
                archive,
                f"{profile}/run1/requests.jsonl",
                requests_bytes,
            )
            add_archive_member(
                archive,
                f"{profile}/experiment_config.env",
                b"request_timeout_s=60\n",
            )
        add_archive_member(archive, "prompt_manifest.jsonl", prompt_bytes)
        add_archive_member(
            archive,
            "image-build-audit/build_context/triton_kernels/matmul_ogs.py",
            b"# kernel\n",
        )
        add_archive_member(
            archive,
            "image-build-audit/build_context/verify_runtime_patch.py",
            b"# verifier\n",
        )

    repository = tmp_path / "public"
    importer.import_evidence(
        cache_on_inspect,
        cache_off_inspect,
        archive_path,
        repository,
    )

    on_workload = repository / "benchmark/workloads/cache-on.yaml"
    off_workload = repository / "benchmark/workloads/cache-off.yaml"
    assert on_workload.read_bytes() == off_workload.read_bytes()
    workload = json.loads(on_workload.read_text(encoding="utf-8"))
    assert workload["requests"][0]["prompt"] == list(range(8))
    assert workload["warmup_requests"][0]["prompt"] == list(range(4))
    profile_text = (
        repository / "profiles/cache-on/profile.yaml"
    ).read_text(encoding="utf-8")
    assert "/srv/" not in profile_text
    evidence = json.loads(
        (
            repository / "reference/gb10/cache-off/legacy-results.json"
        ).read_text(encoding="utf-8")
    )
    assert evidence["eligible_as_strict_reference"] is False
