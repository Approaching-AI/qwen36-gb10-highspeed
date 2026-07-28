from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys

import pytest
import yaml


def load_checker():
    path = Path("tools/check_marketing.py")
    spec = importlib.util.spec_from_file_location("check_marketing", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_renderer():
    path = Path("tools/render_social_preview.py")
    spec = importlib.util.spec_from_file_location("render_social_preview", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def isolated_marketing_root(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    manifest_path = root / "marketing/repository.yaml"
    manifest_path.parent.mkdir(parents=True)
    candidate = "validation/private-reference/test-candidate/candidate.json"
    cache_on = {
        "decode_tps": 74.59870249548247,
        "prefill_tps": 4262.99409807642,
        "ttft_ms": 24815.927533000002,
    }
    cache_on_hit = {
        "decode_tps": 73.80338834423567,
        "prefill_tps": 8294.742187483806,
        "ttft_ms": 7900.908614000001,
    }
    cache_off = {
        "decode_tps": 74.07958192761424,
        "prefill_tps": 4226.181122428368,
        "ttft_ms": 25057.3594175,
    }
    manifest = {
        "schema_version": 1,
        "state": "pre-release",
        "release": "UNRELEASED",
        "model": "Qwen3.6-35B-A3B",
        "draft_model": "Qwen3.6-35B-A3B-DFlash",
        "precision": "BF16",
        "description": (
            "Reproducible full-BF16 Qwen3.6-35B-A3B inference on NVIDIA GB10 / "
            "DGX Spark, powered by tuned SGLang and DFlash."
        ),
        "topics": [
            "qwen3-6",
            "qwen",
            "dgx-spark",
            "nvidia-gb10",
            "sglang",
            "speculative-decoding",
            "dflash",
            "local-llm",
            "llm-inference",
            "reproducible-benchmark",
            "arm64",
            "benchmark",
        ],
        "reference": {
            "certification_level": "PRIVATE_REFERENCE_VALIDATED",
            "candidate": candidate,
            "cache_on": cache_on,
            "cache_on_hit": cache_on_hit,
            "cache_off": cache_off,
        },
        "social_preview": {
            "source": "assets/social-preview.svg",
            "image": "assets/social-preview.png",
            "width": 1280,
            "height": 640,
        },
    }
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    candidate_copy = root / candidate
    candidate_copy.parent.mkdir(parents=True)
    candidate_copy.write_text(
        json.dumps(
            {
                "status": "PRIVATE_REFERENCE_VALIDATED",
                "profiles": [
                    {
                        "profile": "cache-on",
                        "evaluation": {"medians": cache_on},
                        "supplemental_evaluation": {"medians": cache_on_hit},
                    },
                    {
                        "profile": "cache-off",
                        "evaluation": {"medians": cache_off},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    rows = "\n".join(
        (
            _released_row("cache-on", "cold-cache core workload", cache_on),
            _released_row(
                "cache-on-hit", "primed-prefix supplemental workload", cache_on_hit
            ),
            _released_row("cache-off", "uncached cold requests", cache_off),
        )
    )
    candidate_dir = Path(candidate).parent.as_posix()
    (root / "README.md").write_text(
        "# Qwen3.6-35B-A3B on NVIDIA GB10\n\n"
        f"{rows}\n\n"
        f"[candidate summary]({candidate_dir}/report.md)\n"
        f"[cache-on]({candidate_dir}/cache-on/raw-results.json)\n"
        f"[cache-on-hit]({candidate_dir}/cache-on/cache-hit-raw.json)\n"
        f"[cache-off]({candidate_dir}/cache-off/raw-results.json)\n",
        encoding="utf-8",
    )
    (root / "README.zh-CN.md").write_text(
        "# Qwen3.6-35B-A3B on NVIDIA GB10\n",
        encoding="utf-8",
    )
    return root


def test_isolated_marketing_root_is_pre_release_when_live_manifest_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_copy2 = shutil.copy2

    def copy_with_released_live_manifest(source: object, destination: object, *args: object, **kwargs: object) -> str:
        if Path(source) == Path("marketing/repository.yaml"):
            Path(destination).write_text(
                yaml.safe_dump({"state": "released"}), encoding="utf-8"
            )
            return str(destination)
        return str(original_copy2(source, destination, *args, **kwargs))

    monkeypatch.setattr(shutil, "copy2", copy_with_released_live_manifest)

    root = isolated_marketing_root(tmp_path)

    assert load_manifest(root)["state"] == "pre-release"


def released_marketing_root(tmp_path: Path) -> Path:
    root = isolated_marketing_root(tmp_path)
    assets = root / "assets"
    assets.mkdir()
    svg_path = assets / "social-preview.svg"
    svg_path.write_text(
        '<svg width="1280" height="640"><text>Qwen3.6-35B-A3B</text>'
        '<text>Auditable · Evidence-backed · Release certification in progress</text>'
        '<text>PRIVATE REFERENCE VALIDATED · FORMAL RELEASE PENDING</text></svg>',
        encoding="utf-8",
    )
    renderer = load_renderer()
    png = (
        renderer.PNG_SIGNATURE
        + renderer._png_chunk(
            b"IHDR", struct.pack(">IIBBBBB", 1280, 640, 8, 2, 0, 0, 0)
        )
        + renderer._png_chunk(b"IEND", b"")
    )
    (assets / "social-preview.png").write_bytes(
        renderer.embed_source_hash(png, hashlib.sha256(svg_path.read_bytes()).hexdigest())
    )

    manifest = load_manifest(root)
    manifest["state"] = "released"
    manifest["release"] = "v1.0.0"
    reference = manifest["reference"]
    assert isinstance(reference, dict)
    reference.clear()
    reference.update(
        {
            "certification_level": "REPRODUCED_ON_SECOND_GB10",
            "release_lock": "releases/v1.0.0/release-lock.yaml",
            "cache_on": {
                "decode_tps": 74.6,
                "prefill_tps": 4263.0,
                "ttft_ms": 24815.9,
            },
            "cache_on_hit": {
                "decode_tps": 73.8,
                "prefill_tps": 8294.7,
                "ttft_ms": 7900.9,
            },
            "cache_off": {
                "decode_tps": 74.1,
                "prefill_tps": 4226.2,
                "ttft_ms": 25057.4,
            },
        }
    )
    write_manifest(root, manifest)
    (root / "STABLE_RELEASE").write_text("v1.0.0\n", encoding="utf-8")

    lock_path = root / "releases/v1.0.0/release-lock.yaml"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text(
        yaml.safe_dump(
            {
                "release": "v1.0.0",
                "release_state": "final",
                "provenance": {
                    "certification": [
                        {"machine_id": "reference-gb10"},
                        {"machine_id": "test15-gb10"},
                    ]
                },
                "profiles": {
                    "cache-on": {
                        "reference": reference["cache_on"],
                        "supplemental_result": reference["cache_on_hit"],
                    },
                    "cache-off": {"reference": reference["cache_off"]},
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return root


def _released_row(
    profile: str, cache_semantics: str, metrics: object
) -> str:
    assert isinstance(metrics, dict)
    return (
        f"| `{profile}` | {cache_semantics} | "
        f"{float(metrics['ttft_ms']) / 1000:.2f} s | "
        f"{float(metrics['prefill_tps']):,.0f} tok/s | "
        f"**{float(metrics['decode_tps']):.1f} tok/s** |"
    )


def write_final_public_surfaces(root: Path) -> None:
    manifest = load_manifest(root)
    reference = manifest["reference"]
    assert isinstance(reference, dict)
    release_lock = reference["release_lock"]
    assert isinstance(release_lock, str)
    cache_on = reference["cache_on"]
    cache_on_hit = reference["cache_on_hit"]
    cache_off = reference["cache_off"]
    assert isinstance(cache_on, dict)
    rounded_decode = round(float(cache_on["decode_tps"]), 1)
    speed = "74+" if rounded_decode >= 74.0 else f"{rounded_decode:.1f}"

    english_rows = "\n".join(
        (
            _released_row("cache-on", "cold-cache core workload", cache_on),
            _released_row(
                "cache-on-hit", "primed-prefix supplemental workload", cache_on_hit
            ),
            _released_row("cache-off", "uncached cold requests", cache_off),
        )
    )
    (root / "README.md").write_text(
        "[English](README.md) | [简体中文](README.zh-CN.md)\n\n"
        f"# Qwen3.6-35B-A3B at {speed} tok/s on a single NVIDIA GB10\n\n"
        "Full-BF16 Qwen3.6-35B-A3B inference with a tuned SGLang runtime, "
        "Qwen3.6-35B-A3B-DFlash speculative decoding, a signed image, and "
        "independent reproduction on two NVIDIA GB10 systems.\n\n"
        "> **Reproduced on two independent NVIDIA GB10 systems.** `v1.0.0` "
        "binds the source commit, signed image digest, model files, profiles, "
        "workload, raw rounds, and both-machine evidence.\n\n"
        "`REPRODUCED_ON_SECOND_GB10` · `v1.0.0`\n\n"
        "## Reference Performance\n\n"
        "| Profile | Cache semantics | TTFT | Prefill | Decode |\n"
        "| --- | --- | ---: | ---: | ---: |\n"
        f"{english_rows}\n\n"
        f"[Final release lock evidence]({release_lock})\n\n"
        "## Evidence, not screenshots\n",
        encoding="utf-8",
    )
    chinese_rows = "\n".join(
        (
            _released_row("cache-on", "冷缓存核心 workload", cache_on),
            _released_row("cache-on-hit", "已预热前缀补充 workload", cache_on_hit),
            _released_row("cache-off", "无缓存冷请求", cache_off),
        )
    )
    (root / "README.zh-CN.md").write_text(
        "[English](README.md) | [简体中文](README.zh-CN.md)\n\n"
        f"# 单台 NVIDIA GB10 以 {speed} tok/s 运行 Qwen3.6-35B-A3B\n\n"
        "> **已在两台独立 NVIDIA GB10 上完成复现。** `v1.0.0` 锁定源码 commit、"
        "签名镜像 digest、模型文件、profiles、workload、原始轮次和双机证据。\n\n"
        "`REPRODUCED_ON_SECOND_GB10` · `v1.0.0`\n\n"
        "## 参考性能\n\n"
        "| Profile | 缓存语义 | TTFT | Prefill | Decode |\n"
        "| --- | --- | ---: | ---: | ---: |\n"
        f"{chinese_rows}\n\n"
        f"[正式 release-lock 证据]({release_lock})\n\n"
        "## 证据，而非截图\n",
        encoding="utf-8",
    )
    svg_path = root / "assets/social-preview.svg"
    svg_path.write_text(
        svg_path.read_text(encoding="utf-8").replace(
            "Auditable · Evidence-backed · Release certification in progress",
            "Signed · Auditable · Reproduced on two GB10 systems",
        ).replace(
            "Full-BF16 inference at 74 plus tokens per second, with a validated private reference and release certification in progress.",
            "Full-BF16 inference with a signed image and independent reproduction on two GB10 systems.",
        ).replace(
            "PRIVATE REFERENCE VALIDATED  ·  ONE-COMMAND WORKFLOW · FORMAL RELEASE PENDING",
            "SIGNED IMAGE  ·  ONE-COMMAND WORKFLOW · TWO-MACHINE REPRODUCED",
        ).replace(
            "PRIVATE REFERENCE VALIDATED", "SIGNED IMAGE"
        ).replace(
            "FORMAL RELEASE PENDING", "TWO-MACHINE REPRODUCED"
        ),
        encoding="utf-8",
    )
    renderer = load_renderer()
    png_path = root / "assets/social-preview.png"
    png_path.write_bytes(
        renderer.embed_source_hash(
            png_path.read_bytes(), hashlib.sha256(svg_path.read_bytes()).hexdigest()
        )
    )


def load_manifest(root: Path) -> dict[str, object]:
    return yaml.safe_load(
        (root / "marketing/repository.yaml").read_text(encoding="utf-8")
    )


def write_manifest(root: Path, manifest: dict[str, object]) -> None:
    (root / "marketing/repository.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )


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


def test_social_preview_dimensions_are_fixed_by_contract(tmp_path: Path) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)
    manifest = load_manifest(root)
    social_preview = manifest["social_preview"]
    assert isinstance(social_preview, dict)
    social_preview["width"] = 1200
    write_manifest(root, manifest)

    assert "social preview dimensions must be 1280x640" in checker.find_violations(root)


def test_social_preview_png_uses_fixed_dimensions(tmp_path: Path) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)
    manifest = load_manifest(root)
    social_preview = manifest["social_preview"]
    assert isinstance(social_preview, dict)
    social_preview["width"] = 1
    social_preview["height"] = 1
    write_manifest(root, manifest)
    image = root / "assets/social-preview.png"
    image.parent.mkdir()
    image.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">II", 1, 1)
    )

    violations = checker.find_violations(root)
    assert "social preview dimensions must be 1280x640" in violations
    assert "social preview PNG must be 1280x640" in violations


def test_social_preview_has_exact_dimensions_and_complete_model_name() -> None:
    checker = load_checker()
    svg = Path("assets/social-preview.svg").read_text(encoding="utf-8")
    assert 'width="1280"' in svg
    assert 'height="640"' in svg
    assert "Qwen3.6-35B-A3B" in svg
    assert checker._png_size(Path("assets/social-preview.png")) == (1280, 640)


def test_social_preview_copy_is_truthful_for_pre_release() -> None:
    svg = Path("assets/social-preview.svg").read_text(encoding="utf-8")
    state = yaml.safe_load(
        Path("marketing/repository.yaml").read_text(encoding="utf-8")
    )["state"]
    if state == "pre-release":
        assert "Auditable · Evidence-backed · Release certification in progress" in svg
        assert "Signed" not in svg
        assert "REPRODUCTION" not in svg
    else:
        assert state == "released"
        assert "Signed · Auditable · Reproduced on two GB10 systems" in svg
        for stale in (
            "Release certification in progress",
            "PRIVATE REFERENCE VALIDATED",
            "FORMAL RELEASE PENDING",
        ):
            assert stale not in svg


def test_released_title_uses_the_rounded_decode_threshold() -> None:
    checker = load_checker()

    assert checker._released_title(73.96, chinese=False) == (
        "# Qwen3.6-35B-A3B at 74+ tok/s on a single NVIDIA GB10"
    )
    assert checker._released_title(73.94, chinese=True) == (
        "# 单台 NVIDIA GB10 以 73.9 tok/s 运行 Qwen3.6-35B-A3B"
    )


def test_marketing_checker_requires_manifest_referenced_social_preview_assets(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)

    violations = checker.find_violations(root)

    assert "social preview SVG is missing" in violations
    assert "social preview PNG is missing" in violations


def test_marketing_checker_rejects_stale_social_preview_png(tmp_path: Path) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)
    assets = root / "assets"
    assets.mkdir()
    shutil.copy2("assets/social-preview.svg", assets / "social-preview.svg")
    shutil.copy2("assets/social-preview.png", assets / "social-preview.png")
    svg = assets / "social-preview.svg"
    svg.write_bytes(svg.read_bytes() + b"\n<!-- stale source -->\n")

    assert "social preview PNG source hash does not match SVG" in checker.find_violations(
        root
    )


def test_social_preview_renderer_embeds_exact_svg_hash_in_png_metadata() -> None:
    renderer = load_renderer()
    svg_bytes = Path("assets/social-preview.svg").read_bytes()
    png_bytes = Path("assets/social-preview.png").read_bytes()
    source_hash = hashlib.sha256(svg_bytes).hexdigest()

    tagged_png = renderer.embed_source_hash(png_bytes, source_hash)

    assert renderer.source_hash_from_png(tagged_png) == source_hash
    assert renderer.source_hash_from_png(tagged_png) != hashlib.sha256(
        svg_bytes + b"\n<!-- different source -->\n"
    ).hexdigest()


def test_social_preview_renderer_bootstraps_pinned_browser_before_screenshot() -> None:
    renderer = load_renderer()

    commands = renderer.playwright_render_commands(
        Path("/repository"), Path("/output/social-preview.png")
    )

    assert commands == [
        ["npx", "--yes", "playwright@1.56.1", "install", "chromium"],
        [
            "npx",
            "--yes",
            "playwright@1.56.1",
            "screenshot",
            "--viewport-size=1280,640",
            "file:///repository/assets/social-preview.svg",
            "/output/social-preview.png",
        ],
    ]


def test_pre_release_requires_reference_certification(tmp_path: Path) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)
    manifest = load_manifest(root)
    reference = manifest["reference"]
    assert isinstance(reference, dict)
    reference["certification_level"] = "UNVALIDATED"
    write_manifest(root, manifest)

    assert "pre-release reference certification is not validated" in checker.find_violations(root)


def test_released_marketing_is_bound_to_the_final_two_machine_lock(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    root = released_marketing_root(tmp_path)
    write_final_public_surfaces(root)

    assert checker.find_violations(root) == []

    manifest = load_manifest(root)
    reference = manifest["reference"]
    assert isinstance(reference, dict)
    cache_on = reference["cache_on"]
    assert isinstance(cache_on, dict)
    cache_on["decode_tps"] = 80.0
    write_manifest(root, manifest)

    assert any(
        "final release reference" in violation
        for violation in checker.find_violations(root)
    )


def test_released_marketing_rejects_stale_pre_release_public_surfaces(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    root = released_marketing_root(tmp_path)

    violations = checker.find_violations(root)

    for expected in (
        "README.md final release copy does not match marketing manifest",
        "README.zh-CN.md final release copy does not match marketing manifest",
        "social preview does not claim two-machine reproduction",
    ):
        assert expected in violations

    write_final_public_surfaces(root)
    assert checker.find_violations(root) == []


@pytest.mark.parametrize(
    ("relative", "old", "new", "expected"),
    (
        (
            "README.md",
            "Reproduced on two independent NVIDIA GB10 systems.",
            "Reproduced on one NVIDIA GB10 system.",
            "README.md final release copy does not match marketing manifest",
        ),
        (
            "README.zh-CN.md",
            "已在两台独立 NVIDIA GB10 上完成复现。",
            "已在一台 NVIDIA GB10 上完成复现。",
            "README.zh-CN.md final release copy does not match marketing manifest",
        ),
        (
            "assets/social-preview.svg",
            "Signed · Auditable · Reproduced on two GB10 systems",
            "Auditable · Evidence-backed · Release certification in progress",
            "social preview does not claim two-machine reproduction",
        ),
    ),
)
def test_released_marketing_rejects_each_stale_public_surface_mutation(
    tmp_path: Path, relative: str, old: str, new: str, expected: str
) -> None:
    checker = load_checker()
    root = released_marketing_root(tmp_path)
    write_final_public_surfaces(root)
    path = root / relative
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")

    assert expected in checker.find_violations(root)


def test_released_marketing_rejects_an_invalid_release_lock_path_without_crashing(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    root = released_marketing_root(tmp_path)
    manifest = load_manifest(root)
    reference = manifest["reference"]
    assert isinstance(reference, dict)
    reference["release_lock"] = "\x00"
    write_manifest(root, manifest)

    assert "reference release lock path must be repository-relative" in checker.find_violations(
        root
    )


@pytest.mark.parametrize(
    ("release_lock", "lock_release", "expected"),
    (
        (
            "releases/alternate/release-lock.yaml",
            "v1.0.0",
            "reference release lock must match STABLE_RELEASE",
        ),
        (
            "releases/v1.0.0/release-lock.yaml",
            "v1.0.1",
            "reference release lock release must match STABLE_RELEASE",
        ),
    ),
    ids=("wrong-canonical-path", "wrong-lock-release"),
)
def test_released_marketing_binds_release_lock_identity_to_stable_release(
    tmp_path: Path,
    release_lock: str,
    lock_release: str,
    expected: str,
) -> None:
    checker = load_checker()
    root = released_marketing_root(tmp_path)
    manifest = load_manifest(root)
    reference = manifest["reference"]
    assert isinstance(reference, dict)
    reference["release_lock"] = release_lock
    write_manifest(root, manifest)
    target = root / release_lock
    target.parent.mkdir(parents=True, exist_ok=True)
    source = root / "releases/v1.0.0/release-lock.yaml"
    lock = yaml.safe_load(source.read_text(encoding="utf-8"))
    lock["release"] = lock_release
    target.write_text(yaml.safe_dump(lock, sort_keys=False), encoding="utf-8")

    assert expected in checker.find_violations(root)


@pytest.mark.parametrize(
    ("relative", "expected"),
    (
        ("marketing/repository.yaml", "marketing manifest fields are not canonical"),
        ("STABLE_RELEASE", "released marketing must match STABLE_RELEASE"),
        (
            "releases/v1.0.0/release-lock.yaml",
            "released marketing requires a two-machine final lock",
        ),
        ("README.md", "README.md final release copy does not match marketing manifest"),
        ("assets/social-preview.svg", "social preview SVG has wrong size or model name"),
    ),
)
def test_malformed_public_marketing_inputs_produce_controlled_violations(
    tmp_path: Path, relative: str, expected: str
) -> None:
    checker = load_checker()
    root = released_marketing_root(tmp_path)
    write_final_public_surfaces(root)
    (root / relative).write_bytes(b"\xff")

    assert expected in checker.find_violations(root)


def test_description_and_topics_must_be_canonical(tmp_path: Path) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)
    manifest = load_manifest(root)
    manifest["description"] = "Reproducible Qwen3.6-35B-A3B on NVIDIA GB10."
    manifest["topics"] = ["qwen3-6", "extra-topic"]
    write_manifest(root, manifest)

    violations = checker.find_violations(root)
    assert "description is not canonical" in violations
    assert "topics are not canonical" in violations


def test_readme_h1_must_contain_full_model_name(tmp_path: Path) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)
    readme = root / "README.md"
    readme.write_text(
        "Qwen3.6-35B-A3B is described here.\n\n# NVIDIA GB10 inference\n",
        encoding="utf-8",
    )

    assert "README.md does not lead with the full model name" in checker.find_violations(root)


def test_manifest_paths_must_be_safe_repository_relative(tmp_path: Path) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)
    manifest = load_manifest(root)
    reference = manifest["reference"]
    social_preview = manifest["social_preview"]
    assert isinstance(reference, dict)
    assert isinstance(social_preview, dict)
    reference["candidate"] = "../candidate.json"
    social_preview["source"] = "/tmp/social-preview.svg"
    social_preview["image"] = "assets/../social-preview.png"
    write_manifest(root, manifest)

    violations = checker.find_violations(root)
    assert "reference candidate path must be repository-relative" in violations
    assert "social preview source path must be repository-relative" in violations
    assert "social preview image path must be repository-relative" in violations


def test_readme_reference_performance_must_match_marketing_manifest(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)
    readme = root / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8").replace("**74.6 tok/s**", "**74.7 tok/s**", 1),
        encoding="utf-8",
    )

    assert (
        "README cache-on reference-performance row does not match marketing manifest"
        in checker.find_violations(root)
    )


def test_readme_reference_evidence_links_must_match_candidate_path(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)
    readme = root / "README.md"
    reference = load_manifest(root)["reference"]
    assert isinstance(reference, dict)
    raw_results = f"{Path(str(reference['candidate'])).parent.as_posix()}/cache-on/cache-hit-raw.json"
    readme.write_text(
        readme.read_text(encoding="utf-8").replace(raw_results, "missing.json"),
        encoding="utf-8",
    )

    assert (
        "README reference-performance evidence links do not match marketing manifest"
        in checker.find_violations(root)
    )


def test_readme_reference_performance_is_derived_from_manifest(tmp_path: Path) -> None:
    checker = load_checker()
    root = isolated_marketing_root(tmp_path)
    manifest = load_manifest(root)
    reference = manifest["reference"]
    assert isinstance(reference, dict)
    cache_on = reference["cache_on"]
    assert isinstance(cache_on, dict)
    cache_on["decode_tps"] = 80.0
    write_manifest(root, manifest)

    assert (
        "README cache-on reference-performance row does not match marketing manifest"
        in checker.find_violations(root)
    )
