from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import yaml


def load_manifest_tool():
    path = Path("tools/make_model_manifest.py")
    spec = importlib.util.spec_from_file_location("make_model_manifest", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_tiny_model(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "model.safetensors").write_bytes(b"weights")
    (root / "config.json").write_text('{"model":"tiny"}\n', encoding="utf-8")
    (root / ".gitattributes").write_text("*.bin filter=lfs\n", encoding="utf-8")
    (root / "README.md").write_text("documentation\n", encoding="utf-8")
    (root / "LICENSE").write_text("model license\n", encoding="utf-8")
    (root / "configuration.json").write_text("{}\n", encoding="utf-8")
    (root / "architecture.png").write_bytes(b"image")


def test_manifest_is_complete_sorted_and_deterministic(tmp_path: Path) -> None:
    tool = load_manifest_tool()
    model = tmp_path / "model"
    make_tiny_model(model)

    manifest = tool.build_manifest(model, model="main", directory="Tiny")
    output = tmp_path / "manifest.yaml"
    tool.write_manifest(manifest, output)

    assert [item["path"] for item in manifest["files"]] == [
        "config.json",
        "model.safetensors",
    ]
    assert manifest["files"][1]["size"] == len(b"weights")
    assert yaml.safe_load(output.read_text(encoding="utf-8")) == manifest
    first = output.read_bytes()
    tool.write_manifest(
        tool.build_manifest(model, model="main", directory="Tiny"),
        output,
    )
    assert output.read_bytes() == first


def test_compare_reports_the_exact_mismatched_path(tmp_path: Path) -> None:
    tool = load_manifest_tool()
    huggingface = tmp_path / "huggingface"
    modelscope = tmp_path / "modelscope"
    make_tiny_model(huggingface)
    make_tiny_model(modelscope)
    left = tool.build_manifest(huggingface, model="main", directory="Tiny")
    right = tool.build_manifest(modelscope, model="main", directory="Tiny")
    tool.compare_manifests(left, right)

    (modelscope / "model.safetensors").write_bytes(b"changed")
    changed = tool.build_manifest(
        modelscope,
        model="main",
        directory="Tiny",
    )
    with pytest.raises(tool.ManifestError, match="model.safetensors"):
        tool.compare_manifests(left, changed)


def test_manifest_refuses_partial_files_and_symlinks(tmp_path: Path) -> None:
    tool = load_manifest_tool()
    partial_model = tmp_path / "partial"
    make_tiny_model(partial_model)
    (partial_model / "weights.safetensors.part").write_bytes(b"partial")
    with pytest.raises(tool.ManifestError, match="partial"):
        tool.build_manifest(partial_model, model="main", directory="Tiny")

    linked_model = tmp_path / "linked"
    make_tiny_model(linked_model)
    (linked_model / "alias.json").symlink_to(linked_model / "config.json")
    with pytest.raises(tool.ManifestError, match="symlink"):
        tool.build_manifest(linked_model, model="main", directory="Tiny")
