import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_verifier():
    path = Path("container/verify_image.py")
    spec = importlib.util.spec_from_file_location("image_verifier", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_source_manifest_matches_container_inputs() -> None:
    verifier = load_verifier()
    manifest = verifier._load_manifest(Path("container/source-manifest.txt"))

    verifier._verify_sources(manifest, Path("container"))


def test_verifier_checks_base_then_installed_hashes(tmp_path: Path) -> None:
    verifier = load_verifier()
    source_root = tmp_path / "source"
    filesystem_root = tmp_path / "root"
    source = source_root / "overlay/file.py"
    installed = filesystem_root / "opt/file.py"
    source.parent.mkdir(parents=True)
    installed.parent.mkdir(parents=True)
    source.write_bytes(b"patched\n")
    installed.write_bytes(b"base\n")
    manifest = {
        "schema_version": 1,
        "files": [
            {
                "path": "overlay/file.py",
                "installed_path": "/opt/file.py",
                "source_sha256": verifier.sha256_file(source),
                "destination_sha256": verifier.sha256_file(source),
                "size": source.stat().st_size,
                "base_sha256": verifier.sha256_file(installed),
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    verifier.verify(
        manifest_path,
        source_root,
        filesystem_root,
        "preinstall",
        import_modules=False,
    )
    installed.write_bytes(source.read_bytes())
    verifier.verify(
        manifest_path,
        source_root,
        filesystem_root,
        "postinstall",
        import_modules=False,
    )


def test_verifier_rejects_source_hash_drift(tmp_path: Path) -> None:
    verifier = load_verifier()
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "file.py"
    source.write_text("changed\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "files": [
                    {
                        "path": "file.py",
                        "installed_path": None,
                        "source_sha256": "a" * 64,
                        "destination_sha256": "a" * 64,
                        "size": source.stat().st_size,
                        "base_sha256": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="source hash mismatch"):
        verifier.verify(
            manifest_path,
            source_root,
            tmp_path,
            "preinstall",
            import_modules=False,
        )


def test_runtime_import_verification_tracks_explicit_w2_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verifier = load_verifier()
    kernel = SimpleNamespace(
        _w2_fused_reduce_kernel=object(),
        _w2_fused_reduce=object(),
        _try_w2_fused_reduce=object(),
        _w2_fused_reduce_enabled=lambda: True,
        w2_fused_reduce_specializations=object(),
    )
    modules = {
        "sglang": SimpleNamespace(
            __file__="/sgl-workspace/sglang/python/sglang/__init__.py"
        ),
        "sglang.srt.environ": object(),
        "sglang.srt.models.qwen3_5": object(),
        "triton_kernels.matmul_ogs": kernel,
    }
    monkeypatch.setattr(
        verifier.importlib.metadata,
        "version",
        lambda package: "1.9.0",
    )
    monkeypatch.setattr(
        verifier.importlib,
        "import_module",
        lambda name: modules[name],
    )
    monkeypatch.setenv("TRITON_KERNELS_MATMUL_OGS_W2_FUSED_REDUCE", "1")

    verifier._import_runtime(
        {"distro_version": "1.9.0"},
        tmp_path,
    )
