#!/usr/bin/env python3
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import py_compile
from typing import Any


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_source(root: Path, relative: str) -> Path:
    parsed = PurePosixPath(relative)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise RuntimeError(f"unsafe source-manifest path: {relative}")
    return root.joinpath(*parsed.parts)


def _installed(root: Path, absolute: str) -> Path:
    parsed = PurePosixPath(absolute)
    if not parsed.is_absolute() or ".." in parsed.parts:
        raise RuntimeError(f"invalid installed path: {absolute}")
    return root.joinpath(*parsed.parts[1:])


def _load_manifest(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise RuntimeError("source manifest schema_version must equal one")
    if not isinstance(raw.get("files"), list) or not raw["files"]:
        raise RuntimeError("source manifest files must be non-empty")
    return raw


def _verify_sources(manifest: dict[str, Any], source_root: Path) -> None:
    seen: set[str] = set()
    for item in manifest["files"]:
        relative = str(item["path"])
        if relative in seen:
            raise RuntimeError(f"duplicate source-manifest path: {relative}")
        seen.add(relative)
        source = _safe_source(source_root, relative)
        if not source.is_file():
            raise RuntimeError(f"manifest source is missing: {relative}")
        if source.stat().st_size != int(item["size"]):
            raise RuntimeError(f"source size mismatch: {relative}")
        actual = sha256_file(source)
        if actual != str(item["source_sha256"]):
            raise RuntimeError(f"source hash mismatch: {relative}")


def _verify_preinstall(
    manifest: dict[str, Any],
    filesystem_root: Path,
) -> None:
    for item in manifest["files"]:
        base_hash = item.get("base_sha256")
        installed_path = item.get("installed_path")
        if base_hash is None or not installed_path:
            continue
        installed = _installed(filesystem_root, str(installed_path))
        if not installed.is_file():
            raise RuntimeError(
                f"base destination is missing: {installed_path}"
            )
        if sha256_file(installed) != str(base_hash):
            raise RuntimeError(f"base hash mismatch: {installed_path}")


def _verify_postinstall(
    manifest: dict[str, Any],
    filesystem_root: Path,
) -> None:
    for item in manifest["files"]:
        installed_path = item.get("installed_path")
        if not installed_path:
            continue
        installed = _installed(filesystem_root, str(installed_path))
        if not installed.is_file():
            raise RuntimeError(f"installed file is missing: {installed_path}")
        expected = str(item["destination_sha256"])
        if sha256_file(installed) != expected:
            raise RuntimeError(f"installed hash mismatch: {installed_path}")


def _import_runtime(manifest: dict[str, Any], source_root: Path) -> None:
    expected_distro = str(manifest.get("distro_version", ""))
    if importlib.metadata.version("distro") != expected_distro:
        raise RuntimeError("distro package version mismatch")
    for source in (source_root / "sglang-overlay/python").rglob("*.py"):
        py_compile.compile(str(source), doraise=True)

    sglang = importlib.import_module("sglang")
    importlib.import_module("sglang.srt.environ")
    importlib.import_module("sglang.srt.models.qwen3_5")
    kernel = importlib.import_module("triton_kernels.matmul_ogs")
    if not str(Path(sglang.__file__).resolve()).startswith(
        "/sgl-workspace/sglang/python/"
    ):
        raise RuntimeError("SGLang did not import from the audited source tree")
    required_symbols = (
        "_w2_fused_reduce_kernel",
        "_w2_fused_reduce",
        "_try_w2_fused_reduce",
        "_w2_fused_reduce_enabled",
        "w2_fused_reduce_specializations",
    )
    missing = [name for name in required_symbols if not hasattr(kernel, name)]
    if missing:
        raise RuntimeError(f"patched Triton kernel symbols missing: {missing}")
    expected_gate = (
        os.environ.get("TRITON_KERNELS_MATMUL_OGS_W2_FUSED_REDUCE", "")
        .strip()
        .lower()
        in {"1", "true", "yes", "on"}
    )
    if kernel._w2_fused_reduce_enabled() != expected_gate:
        raise RuntimeError("W2 fused reduce gate does not match the environment")


def verify(
    manifest_path: Path,
    source_root: Path,
    filesystem_root: Path,
    phase: str,
    *,
    import_modules: bool = True,
) -> None:
    if phase not in {"preinstall", "postinstall"}:
        raise ValueError(f"unknown verification phase: {phase}")
    manifest = _load_manifest(manifest_path)
    _verify_sources(manifest, source_root)
    for model_path in ("/models/main", "/models/draft"):
        if _installed(filesystem_root, model_path).exists():
            raise RuntimeError(f"model path exists during image build: {model_path}")
    if phase == "preinstall":
        _verify_preinstall(manifest, filesystem_root)
    else:
        _verify_postinstall(manifest, filesystem_root)
        if import_modules:
            _import_runtime(manifest, source_root)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("preinstall", "postinstall"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/opt/qwen36/source-manifest.txt"),
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/opt/qwen36/source"),
    )
    args = parser.parse_args()
    verify(args.manifest, args.source_root, Path("/"), args.phase)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
