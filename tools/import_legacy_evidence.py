#!/usr/bin/env python3
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
from typing import Any

import yaml


ALLOWED_ENVIRONMENT = {
    "SGLANG_ENABLE_SPEC_V2",
    "SGLANG_FORCE_SHARED_EXPERT_FUSION",
    "SGLANG_MOE_CONFIG_DIR",
    "SGLANG_TORCH_NATIVE_SDPA_BACKEND",
    "SGLANG_TORCH_NATIVE_SDPA_LOWER_RIGHT",
    "SGLANG_TRITON_KERNELS_CORRECT_SHARED_FUSION",
    "SGLANG_TRITON_KERNELS_FAST_SHARED_APPEND",
    "SGLANG_TRITON_KERNELS_FUSED_SWIGLU",
    "SGLANG_TRITON_KERNELS_NATIVE_SHARED_FUSION",
    "SGLANG_TRITON_KERNELS_OPT_FLAGS",
    "SGLANG_TRITON_KERNELS_PREALLOC_SECOND_OUTPUT",
    "TRITON_KERNELS_MATMUL_OGS_W2_FUSED_REDUCE",
}
PRIVATE_RE = re.compile(
    r"(?:"
    r"\b10(?:\.\d{1,3}){3}\b|"
    r"\b192\.168(?:\.\d{1,3}){2}\b|"
    r"\b172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}\b|"
    r"/(?:home|Users)/[^/\s]+|"
    + "(?:hf" + "_|ghp" + "_|github_pat_)"
    + r"[A-Za-z0-9_]{12,}"
    r")"
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_ARCHIVE_MEMBER_BYTES = 10 * 1024 * 1024


def _sha256_bytes(value: bytes) -> str:
    return sha256(value).hexdigest()


def _load_single_inspect(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != 1:
        raise ValueError(f"{path} must contain exactly one inspected container")
    inspected = raw[0]
    if not isinstance(inspected, dict):
        raise ValueError(f"{path} inspected container must be an object")
    return inspected


def _server_arguments(command: object) -> list[str]:
    if not isinstance(command, list) or not all(
        isinstance(item, str) for item in command
    ):
        raise ValueError("container Config.Cmd must be a string list")
    arguments = list(command)
    for index in range(len(arguments) - 1):
        if (
            arguments[index] == "-m"
            and arguments[index + 1] == "sglang.launch_server"
        ):
            return arguments[index + 2 :]
    if arguments and arguments[0] == "sglang.launch_server":
        return arguments[1:]
    if arguments and arguments[0].startswith("--"):
        return arguments
    raise ValueError("Config.Cmd does not launch sglang.launch_server")


def _option(arguments: list[str], name: str) -> str:
    try:
        index = arguments.index(name)
    except ValueError as error:
        raise ValueError(f"required option is missing: {name}") from error
    if index + 1 >= len(arguments) or arguments[index + 1].startswith("--"):
        raise ValueError(f"required option has no value: {name}")
    return arguments[index + 1]


def _multi_option(arguments: list[str], name: str) -> list[str]:
    try:
        index = arguments.index(name) + 1
    except ValueError as error:
        raise ValueError(f"required option is missing: {name}") from error
    values: list[str] = []
    while index < len(arguments) and not arguments[index].startswith("--"):
        values.append(arguments[index])
        index += 1
    return values


def _assert_equal(
    arguments: list[str],
    option: str,
    expected: str,
    label: str,
) -> None:
    actual = _option(arguments, option)
    if actual.lower() != expected.lower():
        raise ValueError(f"{label} invariant failed: {actual!r}")


def _assert_invariants(arguments: list[str], profile: str) -> None:
    if profile not in {"cache-on", "cache-off"}:
        raise ValueError(f"unknown profile: {profile}")
    _assert_equal(
        arguments,
        "--speculative-algorithm",
        "DFLASH",
        "speculative algorithm",
    )
    _assert_equal(
        arguments,
        "--speculative-num-draft-tokens",
        "12",
        "draft token count",
    )
    _assert_equal(
        arguments,
        "--speculative-dflash-block-size",
        "12",
        "DFlash block size",
    )
    _assert_equal(
        arguments,
        "--speculative-draft-window-size",
        "8192",
        "DFlash window",
    )
    for option, label in (
        ("--attention-backend", "target attention backend"),
        ("--prefill-attention-backend", "prefill attention backend"),
        ("--decode-attention-backend", "decode attention backend"),
        (
            "--speculative-draft-attention-backend",
            "draft attention backend",
        ),
    ):
        _assert_equal(arguments, option, "flashinfer", label)
    _assert_equal(
        arguments,
        "--chunked-prefill-size",
        "32768",
        "chunked prefill size",
    )
    _assert_equal(
        arguments,
        "--max-prefill-tokens",
        "32768",
        "max prefill tokens",
    )
    graph_sizes = _multi_option(arguments, "--cuda-graph-bs")
    if graph_sizes != ["1", "2", "4"]:
        raise ValueError(f"CUDA Graph batch invariant failed: {graph_sizes}")

    radix_disabled = "--disable-radix-cache" in arguments
    if profile == "cache-on":
        _assert_equal(
            arguments,
            "--mem-fraction-static",
            "0.80",
            "static memory fraction",
        )
        _assert_equal(
            arguments,
            "--mamba-scheduler-strategy",
            "extra_buffer",
            "Mamba scheduler",
        )
        if radix_disabled:
            raise ValueError("cache-on unexpectedly disables Radix Cache")
    else:
        _assert_equal(
            arguments,
            "--mem-fraction-static",
            "0.75",
            "static memory fraction",
        )
        _assert_equal(
            arguments,
            "--mamba-scheduler-strategy",
            "no_buffer",
            "Mamba scheduler",
        )
        if not radix_disabled:
            raise ValueError("cache-off does not disable Radix Cache")


def _parse_environment(raw: object) -> tuple[dict[str, str], str | None]:
    if not isinstance(raw, list):
        raise ValueError("container Config.Env must be a list")
    selected: dict[str, str] = {}
    sglang_commit: str | None = None
    for item in raw:
        if not isinstance(item, str) or "=" not in item:
            continue
        name, value = item.split("=", 1)
        if name == "SGLANG_BUILD_COMMIT":
            sglang_commit = value
        if name not in ALLOWED_ENVIRONMENT:
            continue
        if name == "SGLANG_MOE_CONFIG_DIR":
            value = "/opt/qwen36/moe-config"
        selected[name] = value
    return dict(sorted(selected.items())), sglang_commit


def _normalize_arguments(arguments: list[str]) -> list[str]:
    normalized = list(arguments)
    replacements = {
        "--model-path": "/models/main",
        "--speculative-draft-model-path": "/models/draft",
        "--port": "30000",
    }
    for option, value in replacements.items():
        index = normalized.index(option)
        normalized[index + 1] = value
    return normalized


def _assert_read_only_model_binds(
    inspected: dict[str, Any],
    original_arguments: list[str],
) -> None:
    host_config = inspected.get("HostConfig")
    if not isinstance(host_config, dict):
        raise ValueError("HostConfig is missing")
    binds = host_config.get("Binds")
    if not isinstance(binds, list):
        raise ValueError("HostConfig.Binds is missing")
    destinations: set[str] = set()
    for bind in binds:
        if not isinstance(bind, str):
            continue
        parts = bind.rsplit(":", 2)
        if len(parts) == 3 and parts[2] == "ro":
            destinations.add(parts[1])
    required = {
        _option(original_arguments, "--model-path"),
        _option(original_arguments, "--speculative-draft-model-path"),
    }
    if not required.issubset(destinations):
        raise ValueError("main and draft model binds must both be read-only")
    device_requests = host_config.get("DeviceRequests")
    if not isinstance(device_requests, list) or not device_requests:
        raise ValueError("inspected container does not request a GPU")


def _assert_public(value: object) -> None:
    rendered = json.dumps(value, sort_keys=True)
    match = PRIVATE_RE.search(rendered)
    if match:
        raise ValueError(f"sanitized output retains private value: {match.group(0)}")
    if "PYTHONPATH" in rendered:
        raise ValueError("sanitized output retains host PYTHONPATH")


def sanitize_inspect(path: Path, profile: str) -> dict[str, Any]:
    inspected = _load_single_inspect(path)
    config = inspected.get("Config")
    if not isinstance(config, dict):
        raise ValueError("container Config is missing")
    original_arguments = _server_arguments(config.get("Cmd"))
    _assert_invariants(original_arguments, profile)
    _assert_read_only_model_binds(inspected, original_arguments)
    environment, sglang_commit = _parse_environment(config.get("Env"))
    image_id = str(inspected.get("Image", ""))
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("inspected image identity is not a SHA256")
    normalized = _normalize_arguments(original_arguments)
    result: dict[str, Any] = {
        "schema_version": 1,
        "profile": profile,
        "provenance": {
            "legacy_image_id": image_id,
            "legacy_command_sha256": _sha256_bytes(
                json.dumps(
                    original_arguments,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode()
            ),
            "sglang_commit": sglang_commit,
        },
        "environment": environment,
        "arguments": normalized,
        "mounts": {
            "main_model": "/models/main:ro",
            "draft_model": "/models/draft:ro",
        },
    }
    _assert_public(result)
    return result


def _validated_members(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    members: dict[str, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        parsed = PurePosixPath(member.name)
        if parsed.is_absolute() or ".." in parsed.parts:
            raise ValueError(f"unsafe archive member: {member.name}")
        if member.issym() or member.islnk() or member.isdev():
            raise ValueError(f"unsupported archive member: {member.name}")
        if member.size > MAX_ARCHIVE_MEMBER_BYTES:
            raise ValueError(f"archive member is too large: {member.name}")
        members[member.name] = member
    return members


def _member_bytes(
    archive: tarfile.TarFile,
    members: dict[str, tarfile.TarInfo],
    name: str,
) -> bytes:
    if name not in members or not members[name].isfile():
        raise ValueError(f"required archive member is missing: {name}")
    handle = archive.extractfile(members[name])
    if handle is None:
        raise ValueError(f"cannot read archive member: {name}")
    return handle.read()


def _json_member(
    archive: tarfile.TarFile,
    members: dict[str, tarfile.TarInfo],
    name: str,
) -> Any:
    return json.loads(_member_bytes(archive, members, name))


def _json_lines(value: bytes, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(value.splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{label}:{number} is not an object")
        rows.append(row)
    if not rows:
        raise ValueError(f"{label} is empty")
    return rows


def _env_member(value: bytes) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_line in value.decode("utf-8").splitlines():
        if not raw_line or raw_line.lstrip().startswith("#") or "=" not in raw_line:
            continue
        name, item = raw_line.split("=", 1)
        result[name] = item
    return result


def _workload_request(
    prompt: dict[str, Any],
    *,
    model: str,
    output_tokens: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    token_ids = prompt.get("token_ids")
    target = int(prompt.get("target_prompt_tokens", -1))
    if not isinstance(token_ids, list) or len(token_ids) != target:
        raise ValueError(f"prompt token count is not proven for target {target}")
    if not all(isinstance(item, int) and item >= 0 for item in token_ids):
        raise ValueError(f"prompt token IDs are invalid for target {target}")
    return {
        "ignore_eos": True,
        "max_tokens": output_tokens,
        "min_tokens": output_tokens,
        "model": model,
        "prompt": token_ids,
        "temperature": 0,
        "timeout_seconds": timeout_seconds,
    }


def _dump_json_yaml(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def _write_profile(path: Path, profile: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(profile, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _sanitized_result_rows(
    rows: list[dict[str, Any]],
    targets: tuple[int, ...],
    prompt_hashes: dict[int, str],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    by_target = {
        int(row["target_prompt_tokens"]): row
        for row in rows
        if int(row.get("target_prompt_tokens", -1)) in targets
    }
    if set(by_target) != set(targets):
        raise ValueError("legacy results do not cover every measured target")
    for target in targets:
        row = by_target[target]
        if row.get("error") not in (None, ""):
            raise ValueError(f"legacy request failed for target {target}")
        if row.get("prompt_token_ids_sha256") != prompt_hashes[target]:
            raise ValueError(f"legacy request prompt hash mismatch for {target}")
        usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
        prompt_details = (
            usage.get("prompt_tokens_details")
            if isinstance(usage.get("prompt_tokens_details"), dict)
            else {}
        )
        selected.append(
            {
                "target_prompt_tokens": target,
                "max_output_tokens": int(row["max_output_tokens"]),
                "completion_tokens": int(row["completion_tokens"]),
                "ttft_ms": float(row["ttft_s"]) * 1000,
                "prefill_tps": float(row["prefill_tok_s"]),
                "decode_tps": float(row["decode_tok_s"]),
                "cached_tokens": int(prompt_details.get("cached_tokens", 0)),
                "prompt_token_ids_sha256": prompt_hashes[target],
            }
        )
    return selected


def import_evidence(
    cache_on_inspect: Path,
    cache_off_inspect: Path,
    results_archive: Path,
    repository_root: Path,
) -> None:
    profiles = {
        "cache-on": sanitize_inspect(cache_on_inspect, "cache-on"),
        "cache-off": sanitize_inspect(cache_off_inspect, "cache-off"),
    }
    with tarfile.open(results_archive, "r:gz") as archive:
        members = _validated_members(archive)
        metadata = {
            profile: _json_member(
                archive, members, f"{profile}/run1/metadata.json"
            )
            for profile in profiles
        }
        experiment = {
            profile: _env_member(
                _member_bytes(
                    archive, members, f"{profile}/experiment_config.env"
                )
            )
            for profile in profiles
        }
        result_rows = {
            profile: _json_lines(
                _member_bytes(
                    archive, members, f"{profile}/run1/requests.jsonl"
                ),
                f"{profile}/run1/requests.jsonl",
            )
            for profile in profiles
        }
        prompt_bytes = _member_bytes(
            archive, members, "prompt_manifest.jsonl"
        )
        prompt_rows = _json_lines(prompt_bytes, "prompt_manifest.jsonl")

        runtime_source_names = (
            "image-build-audit/build_context/triton_kernels/matmul_ogs.py",
            "image-build-audit/build_context/verify_runtime_patch.py",
        )
        runtime_sources = {
            name: _member_bytes(archive, members, name)
            for name in runtime_source_names
        }

    on_metadata = metadata["cache-on"]
    off_metadata = metadata["cache-off"]
    comparable_fields = (
        "single_targets",
        "single_output_tokens",
        "sampling",
        "prompt_manifest_sha256",
    )
    for field in comparable_fields:
        if on_metadata.get(field) != off_metadata.get(field):
            raise ValueError(f"core workload differs across profiles: {field}")
    expected_prompt_sha = str(on_metadata["prompt_manifest_sha256"])
    if _sha256_bytes(prompt_bytes) != expected_prompt_sha:
        raise ValueError("prompt manifest SHA256 does not match metadata")

    targets = tuple(int(item) for item in on_metadata["single_targets"])
    if len(targets) != 2 or len(set(targets)) != 2:
        raise ValueError("formal workload must have exactly two prompt targets")
    output_tokens = int(on_metadata["single_output_tokens"])
    if output_tokens < 1:
        raise ValueError("formal output length is invalid")
    timeouts = {
        int(experiment[profile]["request_timeout_s"])
        for profile in profiles
    }
    if len(timeouts) != 1:
        raise ValueError("request timeout differs across profiles")
    timeout_seconds = timeouts.pop()

    single_prompts = {
        int(row["target_prompt_tokens"]): row
        for row in prompt_rows
        if row.get("kind") == "single"
        and int(row.get("concurrency", 0)) == 1
        and int(row.get("request_index", -1)) == 0
    }
    if not set(targets).issubset(single_prompts):
        raise ValueError("prompt manifest does not contain every measured target")
    prompt_hashes = {
        target: str(single_prompts[target]["token_ids_sha256"])
        for target in targets
    }
    if any(not SHA256_RE.fullmatch(item) for item in prompt_hashes.values()):
        raise ValueError("prompt manifest contains an invalid token hash")
    warmup_candidates = [
        row
        for target, row in single_prompts.items()
        if target not in targets and target < min(targets)
    ]
    if not warmup_candidates:
        raise ValueError("a distinct warmup prompt is required")
    warmup_prompt = max(
        warmup_candidates,
        key=lambda row: int(row["target_prompt_tokens"]),
    )

    served_model = _option(profiles["cache-on"]["arguments"], "--served-model-name")
    measured_requests = [
        _workload_request(
            single_prompts[target],
            model=served_model,
            output_tokens=output_tokens,
            timeout_seconds=timeout_seconds,
        )
        for target in targets
    ]
    warmup_requests = [
        _workload_request(
            warmup_prompt,
            model=served_model,
            output_tokens=16,
            timeout_seconds=timeout_seconds,
        )
    ]
    workload = {
        "schema_version": 1,
        "name": "qwen36-gb10-core-cold-cache",
        "methodology": {
            "rounds": 3,
            "cache_policy": "flush_before_each_round",
            "legacy_prompt_manifest_sha256": expected_prompt_sha,
            "legacy_random_seed": "not_set",
            "measured_prompt_token_ids_sha256": [
                prompt_hashes[target] for target in targets
            ],
        },
        "endpoint": "http://127.0.0.1:30000/v1/completions",
        "clear_cache_url": "http://127.0.0.1:30000/flush_cache",
        "concurrency": 1,
        "warmup_requests": warmup_requests,
        "requests": measured_requests,
    }
    _assert_public(workload)

    workload_dir = repository_root / "benchmark" / "workloads"
    _dump_json_yaml(workload_dir / "cache-on.yaml", workload)
    shutil.copyfile(
        workload_dir / "cache-on.yaml", workload_dir / "cache-off.yaml"
    )
    hit_prime = dict(measured_requests[0])
    hit_prime["max_tokens"] = 1
    hit_prime["min_tokens"] = 1
    hit_workload = {
        **workload,
        "name": "qwen36-gb10-cache-hit-supplemental",
        "methodology": {
            **workload["methodology"],
            "cache_policy": "flush_then_prime_same_prefix",
            "strict_acceptance_metric": False,
        },
        "warmup_requests": [hit_prime],
        "requests": [measured_requests[0]],
    }
    _dump_json_yaml(workload_dir / "cache-on-hit.yaml", hit_workload)

    for profile_name, profile in profiles.items():
        _write_profile(
            repository_root / "profiles" / profile_name / "profile.yaml",
            profile,
        )
        sanitized_rows = _sanitized_result_rows(
            result_rows[profile_name], targets, prompt_hashes
        )
        evidence = {
            "schema_version": 1,
            "profile": profile_name,
            "historical_only": True,
            "eligible_as_strict_reference": False,
            "reason": (
                "legacy evidence has one measured round; the public release "
                "requires three cold-cache rounds"
            ),
            "prompt_manifest_sha256": expected_prompt_sha,
            "samples": sanitized_rows,
        }
        _assert_public(evidence)
        _dump_json_yaml(
            repository_root
            / "reference"
            / "gb10"
            / profile_name
            / "legacy-results.json",
            evidence,
        )

    sanitized_runtime = repository_root / ".data" / "sanitized-runtime"
    runtime_manifest: list[dict[str, object]] = []
    for archive_name, content in runtime_sources.items():
        relative = archive_name.removeprefix(
            "image-build-audit/build_context/"
        )
        target = sanitized_runtime / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        runtime_manifest.append(
            {
                "path": relative,
                "size": len(content),
                "sha256": _sha256_bytes(content),
            }
        )
    _dump_json_yaml(
        sanitized_runtime / "manifest.json",
        {"schema_version": 1, "files": runtime_manifest},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-on-inspect", type=Path, required=True)
    parser.add_argument("--cache-off-inspect", type=Path, required=True)
    parser.add_argument("--results-archive", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, required=True)
    args = parser.parse_args()
    import_evidence(
        args.cache_on_inspect,
        args.cache_off_inspect,
        args.results_archive,
        args.repository_root.resolve(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
