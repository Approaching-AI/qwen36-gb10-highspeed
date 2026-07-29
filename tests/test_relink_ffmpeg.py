from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest


def load_relinker():
    path = Path("container/relink_ffmpeg.py")
    spec = importlib.util.spec_from_file_location("relink_ffmpeg", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_library(path: Path, payload: bytes = b"library") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_relink_reuses_fixed_pyav_ffmpeg_and_removes_vulnerable_copies(
    tmp_path: Path,
) -> None:
    relinker = load_relinker()
    site_packages = tmp_path / "site-packages"
    fixed = site_packages / "av.libs"
    decord_libs = site_packages / "decord2.libs"
    opencv_libs = site_packages / "opencv_python_headless.libs"

    fixed_names = {
        "libavcodec-fixed001.so.62.28.102",
        "libavdevice-fixed001.so.62.3.102",
        "libavfilter-fixed001.so.11.14.102",
        "libavformat-fixed001.so.62.12.102",
        "libavutil-fixed001.so.60.26.102",
        "libswresample-fixed001.so.6.3.102",
        "libswscale-fixed001.so.9.5.102",
        "libsupport-fixed.so.1",
    }
    for name in fixed_names:
        _write_library(fixed / name, name.encode())

    decord_old = {
        "libavcodec-oldold01.so.62.28.101",
        "libavdevice-oldold01.so.62.3.101",
        "libavfilter-oldold01.so.11.14.101",
        "libavformat-oldold01.so.62.12.101",
        "libavutil-oldold01.so.60.26.101",
        "libswresample-oldold01.so.6.3.101",
        "libswscale-oldold01.so.9.5.101",
    }
    opencv_old = {
        "libavcodec-cvcvcv01.so.62.28.101",
        "libavformat-cvcvcv01.so.62.12.101",
        "libavutil-cvcvcv01.so.60.26.101",
        "libswresample-cvcvcv01.so.6.3.101",
        "libswscale-cvcvcv01.so.9.5.101",
    }
    for name in decord_old:
        _write_library(decord_libs / name, b"vulnerable")
    for name in opencv_old:
        _write_library(opencv_libs / name, b"vulnerable")
    _write_library(decord_libs / "libsupport-fixed.so.1", b"stale")

    decord_extension = site_packages / "decord/libdecord.so"
    opencv_extension = site_packages / "cv2/cv2.abi3.so"
    _write_library(
        decord_extension,
        b"\0".join(name.encode() for name in sorted(decord_old)) + b"\0",
    )
    _write_library(
        opencv_extension,
        b"\0".join(
            name.encode()
            for name in sorted(opencv_old)
            if not name.startswith("libswresample")
        )
        + b"\0",
    )

    relinker.relink(site_packages)

    assert not any((decord_libs / name).exists() for name in decord_old)
    assert not any((opencv_libs / name).exists() for name in opencv_old)
    for target in (decord_libs, opencv_libs):
        for name in fixed_names:
            installed = target / name
            assert installed.is_file()
            assert os.stat(installed).st_ino == os.stat(fixed / name).st_ino

    decord_payload = decord_extension.read_bytes()
    opencv_payload = opencv_extension.read_bytes()
    for prefix in relinker.FFMPEG_PREFIXES:
        fixed_name = next(name for name in fixed_names if name.startswith(prefix))
        assert fixed_name.encode() in decord_payload
        if prefix not in {"libavdevice", "libavfilter", "libswresample"}:
            assert fixed_name.encode() in opencv_payload
    assert not any(name.encode() in decord_payload for name in decord_old)
    assert not any(name.encode() in opencv_payload for name in opencv_old)


def test_relink_refuses_ambiguous_fixed_libraries(tmp_path: Path) -> None:
    relinker = load_relinker()
    fixed = tmp_path / "av.libs"
    fixed.mkdir()
    for prefix in relinker.FFMPEG_PREFIXES:
        _write_library(fixed / f"{prefix}-fixed.so.1")
    _write_library(fixed / "libavcodec-second.so.1")

    with pytest.raises(RuntimeError, match="exactly one fixed libavcodec"):
        relinker._fixed_ffmpeg_libraries(fixed)
