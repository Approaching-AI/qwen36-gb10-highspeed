#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path


FFMPEG_PREFIXES = (
    "libavcodec",
    "libavdevice",
    "libavfilter",
    "libavformat",
    "libavutil",
    "libswresample",
    "libswscale",
)


def _one_library(directory: Path, prefix: str, description: str) -> Path:
    matches = sorted(directory.glob(f"{prefix}-*.so.*"))
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one {description} {prefix} library, "
            f"found {len(matches)}"
        )
    return matches[0]


def _fixed_ffmpeg_libraries(directory: Path) -> dict[str, Path]:
    return {
        prefix: _one_library(directory, prefix, "fixed")
        for prefix in FFMPEG_PREFIXES
    }


def _replace_needed(extension: Path, old: Path, fixed: Path) -> None:
    old_name = old.name.encode()
    fixed_name = fixed.name.encode()
    if len(old_name) != len(fixed_name):
        raise RuntimeError(
            f"ELF dependency names differ in length: {old.name} -> {fixed.name}"
        )
    payload = extension.read_bytes()
    marker = old_name + b"\0"
    if payload.count(marker) != 1:
        raise RuntimeError(
            f"expected one ELF dependency {old.name} in {extension}"
        )
    extension.write_bytes(payload.replace(marker, fixed_name + b"\0", 1))


def _link_fixed_runtime(fixed_directory: Path, target: Path) -> None:
    for source in sorted(fixed_directory.iterdir()):
        if not source.is_file():
            continue
        destination = target / source.name
        if destination.exists():
            destination.unlink()
        os.link(source, destination)


def _relink_extension(
    fixed: dict[str, Path],
    fixed_directory: Path,
    target_directory: Path,
    extension: Path,
    patch_prefixes: tuple[str, ...],
) -> None:
    old: dict[str, Path] = {}
    for prefix in FFMPEG_PREFIXES:
        matches = sorted(target_directory.glob(f"{prefix}-*.so.*"))
        if len(matches) > 1:
            raise RuntimeError(
                f"expected at most one bundled {prefix} library, "
                f"found {len(matches)}"
            )
        if matches:
            old[prefix] = matches[0]
    for prefix in patch_prefixes:
        if prefix not in old:
            raise RuntimeError(f"missing bundled {prefix} library")
        _replace_needed(extension, old[prefix], fixed[prefix])
    _link_fixed_runtime(fixed_directory, target_directory)
    for path in old.values():
        path.unlink()


def relink(site_packages: Path) -> None:
    fixed_directory = site_packages / "av.libs"
    fixed = _fixed_ffmpeg_libraries(fixed_directory)
    _relink_extension(
        fixed,
        fixed_directory,
        site_packages / "decord2.libs",
        site_packages / "decord/libdecord.so",
        FFMPEG_PREFIXES,
    )
    _relink_extension(
        fixed,
        fixed_directory,
        site_packages / "opencv_python_headless.libs",
        site_packages / "cv2/cv2.abi3.so",
        ("libavcodec", "libavformat", "libavutil", "libswscale"),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--site-packages",
        type=Path,
        default=Path("/usr/local/lib/python3.12/dist-packages"),
    )
    args = parser.parse_args()
    relink(args.site_packages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
