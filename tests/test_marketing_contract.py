from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import yaml


def load_checker():
    path = Path("tools/check_marketing.py")
    spec = importlib.util.spec_from_file_location("check_marketing", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_marketing_manifest_is_valid() -> None:
    checker = load_checker()
    assert checker.find_violations(Path(".")) == []


def test_manifest_uses_complete_model_names() -> None:
    data = yaml.safe_load(
        Path("marketing/repository.yaml").read_text(encoding="utf-8")
    )
    assert data["model"] == "Qwen3.6-35B-A3B"
    assert data["draft_model"] == "Qwen3.6-35B-A3B-DFlash"
    assert data["precision"] == "BF16"
    assert "Qwen3.6-35B-A3B" in data["description"]
    assert "NVIDIA GB10" in data["description"]
    assert "DGX Spark" in data["description"]


def test_topics_cover_model_hardware_and_runtime() -> None:
    data = yaml.safe_load(
        Path("marketing/repository.yaml").read_text(encoding="utf-8")
    )
    topics = set(data["topics"])
    assert {
        "qwen3-6",
        "dgx-spark",
        "nvidia-gb10",
        "sglang",
        "speculative-decoding",
        "local-llm",
        "llm-inference",
        "reproducible-benchmark",
        "arm64",
    } <= topics
