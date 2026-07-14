#!/usr/bin/env python3
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from typing import Any

import yaml

from qwen36_repro.download import download_model
from qwen36_repro.lockfile import FileSpec, ModelSpec, SourceSpec


CHUNK_BYTES = 8 * 1024 * 1024
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
DOCUMENTATION_IMAGE_SUFFIXES = {
    ".avif",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".svg",
    ".webp",
}
HUB_METADATA_PREFIXES = (
    (".cache", "huggingface"),
    (".cache", "modelscope"),
    (".huggingface",),
    (".modelscope",),
)
NON_RUNTIME_METADATA_FILENAMES = {
    ".gitattributes",
    "LICENSE",
    "README.md",
    "configuration.json",
}
PARTIAL_SUFFIXES = (".incomplete", ".lock", ".part", ".partial", ".tmp")


class ManifestError(ValueError):
    pass


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative(value: str, label: str) -> str:
    parsed = PurePosixPath(value)
    if not value or parsed.is_absolute() or ".." in parsed.parts:
        raise ManifestError(f"{label} must be a safe relative path")
    return parsed.as_posix()


def _is_hub_metadata(relative: PurePosixPath) -> bool:
    parts = relative.parts
    return relative.name in NON_RUNTIME_METADATA_FILENAMES or any(
        parts[: len(prefix)] == prefix for prefix in HUB_METADATA_PREFIXES
    )


def _is_documentation_image(relative: PurePosixPath) -> bool:
    return relative.suffix.lower() in DOCUMENTATION_IMAGE_SUFFIXES


def _is_partial(relative: PurePosixPath) -> bool:
    lowered = relative.name.lower()
    return lowered.endswith(PARTIAL_SUFFIXES)


def _walk_model(root: Path) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for directory, directory_names, file_names in os.walk(
        root,
        topdown=True,
        followlinks=False,
    ):
        current = Path(directory)
        for name in list(directory_names):
            path = current / name
            relative = PurePosixPath(path.relative_to(root).as_posix())
            if path.is_symlink():
                raise ManifestError(f"symlink is forbidden: {relative}")
            if _is_hub_metadata(relative):
                directory_names.remove(name)
        for name in file_names:
            path = current / name
            relative = PurePosixPath(path.relative_to(root).as_posix())
            if path.is_symlink():
                raise ManifestError(f"symlink is forbidden: {relative}")
            mode = path.lstat().st_mode
            if not stat.S_ISREG(mode):
                raise ManifestError(f"non-regular file is forbidden: {relative}")
            if _is_hub_metadata(relative) or _is_documentation_image(relative):
                continue
            if _is_partial(relative):
                raise ManifestError(f"partial file is forbidden: {relative}")
            safe = _safe_relative(relative.as_posix(), "model file path")
            try:
                path.resolve(strict=True).relative_to(root)
            except ValueError as error:
                raise ManifestError(f"file leaves model root: {relative}") from error
            files.append((safe, path))
    return sorted(files, key=lambda item: item[0])


def build_manifest(
    root: Path,
    *,
    model: str,
    directory: str,
) -> dict[str, Any]:
    try:
        resolved = root.resolve(strict=True)
    except FileNotFoundError as error:
        raise ManifestError(f"model root does not exist: {root}") from error
    if not resolved.is_dir():
        raise ManifestError(f"model root is not a directory: {root}")
    if model not in {"main", "draft"}:
        raise ManifestError("model must be main or draft")
    safe_directory = _safe_relative(directory, "model directory")
    if "/" in safe_directory:
        raise ManifestError("model directory must contain exactly one component")

    inventory = [
        {
            "path": relative,
            "size": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for relative, path in _walk_model(resolved)
    ]
    paths = {str(item["path"]) for item in inventory}
    if "config.json" not in paths:
        raise ManifestError("runtime-required config.json is missing")
    if not any(path.endswith(".safetensors") for path in paths):
        raise ManifestError("at least one safetensors file is required")
    return {
        "schema_version": 1,
        "model": model,
        "directory": safe_directory,
        "files": inventory,
    }


def _validated_manifest(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ManifestError(f"{label} schema_version must equal one")
    if value.get("model") not in {"main", "draft"}:
        raise ManifestError(f"{label} model must be main or draft")
    _safe_relative(str(value.get("directory", "")), f"{label} directory")
    raw_files = value.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ManifestError(f"{label} files must be a non-empty list")
    previous = ""
    seen: set[str] = set()
    for item in raw_files:
        if not isinstance(item, dict):
            raise ManifestError(f"{label} file entry must be a mapping")
        path = _safe_relative(str(item.get("path", "")), f"{label} file path")
        if path in seen:
            raise ManifestError(f"{label} duplicate path: {path}")
        if previous and path < previous:
            raise ManifestError(f"{label} paths must be sorted")
        seen.add(path)
        previous = path
        try:
            size = int(item["size"])
        except (KeyError, TypeError, ValueError) as error:
            raise ManifestError(f"{label} invalid size: {path}") from error
        if size < 0 or not SHA256_RE.fullmatch(str(item.get("sha256", ""))):
            raise ManifestError(f"{label} invalid size or SHA256: {path}")
    return value


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ManifestError(f"unable to read model manifest: {path}") from error
    return _validated_manifest(value, path.name)


def write_manifest(manifest: dict[str, Any], output: Path) -> None:
    _validated_manifest(manifest, "manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered = yaml.safe_dump(
        manifest,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=output.parent,
        prefix=f".{output.name}.",
        delete=False,
    ) as handle:
        handle.write(rendered)
        temporary = Path(handle.name)
    temporary.replace(output)


def compare_manifests(
    left: dict[str, Any],
    right: dict[str, Any],
) -> None:
    left = _validated_manifest(left, "left manifest")
    right = _validated_manifest(right, "right manifest")
    if left["model"] != right["model"]:
        raise ManifestError("model identity mismatch")
    left_files = {str(item["path"]): item for item in left["files"]}
    right_files = {str(item["path"]): item for item in right["files"]}
    for path in sorted(set(left_files) | set(right_files)):
        if path not in left_files:
            raise ManifestError(f"file only exists in right manifest: {path}")
        if path not in right_files:
            raise ManifestError(f"file only exists in left manifest: {path}")
        for field in ("size", "sha256"):
            if left_files[path][field] != right_files[path][field]:
                raise ManifestError(f"{field} mismatch for {path}")


def download_source_snapshot(
    *,
    source: str,
    repo: str,
    revision: str,
    canonical_manifest: dict[str, Any],
    destination: Path,
) -> dict[str, Any]:
    canonical = _validated_manifest(canonical_manifest, "canonical manifest")
    if source not in {"huggingface", "modelscope"}:
        raise ManifestError("download source must be huggingface or modelscope")
    if not repo or not REVISION_RE.fullmatch(revision):
        raise ManifestError("repository and 40-character revision are required")
    spec = ModelSpec(
        directory=str(canonical["directory"]),
        sources={source: SourceSpec(repo, revision)},
        files=tuple(
            FileSpec(str(item["path"]), int(item["size"]), str(item["sha256"]))
            for item in canonical["files"]
        ),
    )
    download_model(spec, destination, source)
    downloaded = build_manifest(
        destination / spec.directory,
        model=str(canonical["model"]),
        directory=spec.directory,
    )
    compare_manifests(canonical, downloaded)
    return downloaded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--model", choices=("main", "draft"), required=True)
    parser.add_argument("--directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument(
        "--download-source",
        choices=("huggingface", "modelscope"),
    )
    parser.add_argument("--repo")
    parser.add_argument("--revision")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--destination", type=Path)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.download_source:
            if not all((args.repo, args.revision, args.manifest, args.destination)):
                parser.error(
                    "download mode requires --repo, --revision, --manifest, and --destination"
                )
            canonical = load_manifest(args.manifest)
            if canonical["model"] != args.model:
                raise ManifestError("--model does not match canonical manifest")
            manifest = download_source_snapshot(
                source=args.download_source,
                repo=args.repo,
                revision=args.revision,
                canonical_manifest=canonical,
                destination=args.destination,
            )
            output = args.output or args.destination / f"{args.model}-manifest.yaml"
            write_manifest(manifest, output)
            return 0

        if args.root is None or args.output is None:
            parser.error("local mode requires root and --output")
        directory = args.directory or args.root.resolve().name
        manifest = build_manifest(
            args.root,
            model=args.model,
            directory=directory,
        )
        if args.compare:
            other = (
                build_manifest(
                    args.compare,
                    model=args.model,
                    directory=directory,
                )
                if args.compare.is_dir()
                else load_manifest(args.compare)
            )
            compare_manifests(manifest, other)
        write_manifest(manifest, args.output)
        return 0
    except ManifestError as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
