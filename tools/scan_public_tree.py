#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from qwen36_repro.public_evidence import (
    PUBLIC_TEXT_CHECKS,
    PublicEvidenceError,
    assert_public_spdx_document,
    assert_public_vulnerability_document,
)


MAX_PUBLIC_FILE_BYTES = 10 * 1024 * 1024
MAX_RELEASE_EVIDENCE_BYTES = 64 * 1024 * 1024
MODEL_SUFFIXES = {
    ".bin",
    ".ckpt",
    ".gguf",
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
}
EXCLUDED_PARTS = {
    ".data",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    ".worktrees",
    "__pycache__",
    "runs",
}
FORBIDDEN_GENERATED_PARTS = {
    ".data",
    "private-evidence",
    "private-runs",
}
EXCLUDED_PREFIXES = ("docs/superpowers/",)


def _git_candidates(root: Path) -> list[Path] | None:
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [
        root / item.decode("utf-8")
        for item in result.stdout.split(b"\0")
        if item
    ]


def _walk_candidates(root: Path) -> list[Path]:
    walk_excluded = EXCLUDED_PARTS - FORBIDDEN_GENERATED_PARTS
    return [
        path
        for path in root.rglob("*")
        if not any(
            part in walk_excluded
            for part in path.relative_to(root).parts
        )
    ]


def _candidate_paths(root: Path) -> list[Path]:
    candidates = _git_candidates(root)
    return candidates if candidates is not None else _walk_candidates(root)


def _release_evidence_filename(relative: str) -> str:
    parts = Path(relative).parts
    if (
        len(parts) != 4
        or parts[0] != "releases"
        or parts[2] != "evidence"
    ):
        return ""
    filename = parts[3]
    if (
        len(filename) > 65
        and filename[64] == "-"
        and all(character in "0123456789abcdef" for character in filename[:64])
    ):
        filename = filename[65:]
    return filename


def _is_large_release_evidence(relative: str) -> bool:
    return _release_evidence_filename(relative) in {
        "sbom.spdx.json",
        "vulnerability-report.json",
    }


def find_violations(
    root: Path,
    *,
    forbidden_values: tuple[str, ...] = (),
) -> list[str]:
    root = root.resolve()
    violations: list[str] = []
    for path in sorted(_candidate_paths(root), key=lambda item: str(item)):
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            violations.append(f"path leaves repository: {path}")
            continue
        if any(relative.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
            continue
        parts = Path(relative).parts
        generated = next(
            (
                part
                for part in parts
                if part in FORBIDDEN_GENERATED_PARTS
            ),
            None,
        )
        if generated is not None:
            violations.append(
                f"{relative}: generated private validation directory "
                f"is forbidden: {generated}"
            )
            continue
        if any(part in EXCLUDED_PARTS for part in Path(relative).parts):
            continue

        if path.is_symlink():
            try:
                path.resolve().relative_to(root)
            except ValueError:
                violations.append(f"{relative}: symlink leaves repository")
            continue
        if not path.is_file():
            continue
        size = path.stat().st_size
        size_limit = (
            MAX_RELEASE_EVIDENCE_BYTES
            if _is_large_release_evidence(relative)
            else MAX_PUBLIC_FILE_BYTES
        )
        if size > size_limit:
            violations.append(
                f"{relative}: file exceeds {size_limit} bytes"
            )
            continue
        if path.suffix.lower() in MODEL_SUFFIXES:
            violations.append(f"{relative}: model weight extension is forbidden")

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        structured_check = None
        document_name = _release_evidence_filename(relative) or path.name
        if document_name == "sbom.spdx.json":
            structured_check = assert_public_spdx_document
        elif document_name == "vulnerability-report.json":
            structured_check = assert_public_vulnerability_document
        if structured_check is not None:
            try:
                structured_check(json.loads(text), relative)
            except (json.JSONDecodeError, PublicEvidenceError) as error:
                violations.append(f"{relative}: {error}")
        else:
            for pattern, label in PUBLIC_TEXT_CHECKS:
                if pattern.search(text):
                    scanner_label = (
                        "shell password assignment"
                        if label == "password assignment"
                        else label
                    )
                    violations.append(
                        f"{relative}: {scanner_label} detected"
                    )
        for value in forbidden_values:
            if value and value in text:
                violations.append(f"{relative}: forbidden private value detected")
    return violations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--forbidden-env",
        action="append",
        default=["QWEN36_PRIVATE_USERNAME"],
        help="environment variable whose value must not occur",
    )
    args = parser.parse_args()
    forbidden_values = tuple(
        os.environ.get(name, "") for name in args.forbidden_env
    )
    violations = find_violations(
        args.root,
        forbidden_values=forbidden_values,
    )
    for violation in violations:
        print(violation)
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
