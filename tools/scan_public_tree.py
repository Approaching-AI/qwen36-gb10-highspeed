#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess


MAX_PUBLIC_FILE_BYTES = 10 * 1024 * 1024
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

PRIVATE_IP_RE = re.compile(
    r"(?<![\d.])(?:"
    r"10(?:\.\d{1,3}){3}|"
    r"192\.168(?:\.\d{1,3}){2}|"
    r"172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}"
    r")(?!\.\d)"
)
HOME_RE = re.compile(r"/(?:home|Users)/[^/\s]+")
TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "hf"
    + r"_[A-Za-z0-9]{20,}|"
    + "ghp"
    + r"_[A-Za-z0-9]{20,}|"
    + "github"
    + r"_pat_[A-Za-z0-9_]{20,}"
    + r")(?![A-Za-z0-9_])"
)
PASSWORD_RE = re.compile(
    r"(?i)\b(?:password|passwd|secret)\s*[:=]\s*"
    r"(?!\$\{|<|\[REDACTED)[\"']?[^\s\"']{6,}"
)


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
        if size > MAX_PUBLIC_FILE_BYTES:
            violations.append(
                f"{relative}: file exceeds {MAX_PUBLIC_FILE_BYTES} bytes"
            )
            continue
        if path.suffix.lower() in MODEL_SUFFIXES:
            violations.append(f"{relative}: model weight extension is forbidden")

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        checks = (
            (PRIVATE_IP_RE, "private IPv4 value"),
            (HOME_RE, "private home path"),
            (TOKEN_RE, "access token"),
            (PASSWORD_RE, "shell password assignment"),
        )
        for pattern, label in checks:
            if pattern.search(text):
                violations.append(f"{relative}: {label} detected")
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
