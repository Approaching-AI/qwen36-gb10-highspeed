from __future__ import annotations

from pathlib import Path
import re

import yaml


LOCAL_LINK_RE = re.compile(r"\[[^]]+\]\((?!https?://|#)([^)]+)\)")

OPERATIONAL_GUIDES = (
    "private-validation.md",
    "reproduction.md",
    "troubleshooting.md",
)

TECHNICAL_GUIDES = (
    "benchmark-methodology.md",
    "build-from-source.md",
    "licenses.md",
    "release-process.md",
)

README_SWITCH = "[English](README.md) | [简体中文](README.zh-CN.md)"
SECURITY_SWITCH = "[English](SECURITY.md) | [简体中文](SECURITY.zh-CN.md)"
VALIDATION_SWITCH = "[English](README.md) | [简体中文](README.zh-CN.md)"

ROOT_PAIRS = (
    (Path("README.md"), Path("README.zh-CN.md")),
    (Path("SECURITY.md"), Path("SECURITY.zh-CN.md")),
    (Path("validation/README.md"), Path("validation/README.zh-CN.md")),
)


def fenced_code_blocks(text: str) -> list[str]:
    return re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.DOTALL)


def assert_guide_pair(filename: str) -> tuple[str, str]:
    english_path = Path("docs/en") / filename
    chinese_path = Path("docs/zh-CN") / filename
    assert english_path.is_file()
    assert chinese_path.is_file()
    english = english_path.read_text(encoding="utf-8")
    chinese = chinese_path.read_text(encoding="utf-8")
    assert english.splitlines()[0] == (
        f"[English]({filename}) | [简体中文](../zh-CN/{filename})"
    )
    assert chinese.splitlines()[0] == (
        f"[English](../en/{filename}) | [简体中文]({filename})"
    )
    assert fenced_code_blocks(english) == fenced_code_blocks(chinese)
    return english, chinese


def issue_fields(path: Path) -> dict[str, dict[str, object]]:
    issue = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        str(item["id"]): item
        for item in issue["body"]
        if isinstance(item, dict) and item.get("id")
    }


def test_operational_guides_have_complete_language_pairs() -> None:
    required = {
        "PRIVATE_REFERENCE_VALIDATED",
        "UNRELEASED",
        "Hugging Face",
        "ModelScope",
    }
    for filename in OPERATIONAL_GUIDES:
        english, chinese = assert_guide_pair(filename)
        if filename == "private-validation.md":
            for value in required:
                assert value in english
                assert value in chinese


def test_technical_guides_have_complete_language_pairs() -> None:
    for filename in TECHNICAL_GUIDES:
        english, chinese = assert_guide_pair(filename)
        immutable_token = re.compile(r"(?<![0-9a-f])[0-9a-f]{40,64}(?![0-9a-f])")
        assert set(immutable_token.findall(english)) == set(
            immutable_token.findall(chinese)
        )
        if filename == "benchmark-methodology.md":
            for value in ("prompt_tokens / ttft_s", "CV ≤ 3%", "±5%"):
                assert value in english
                assert value in chinese
        if filename == "licenses.md":
            for value in (
                "LEGAL_REVIEW_REQUIRED",
                "approved-upstream-download-only",
                "redistribution_allowed: false",
            ):
                assert value in english
                assert value in chinese
        if filename == "release-process.md":
            for value in (
                "PRIVATE_REFERENCE_VALIDATED",
                "UNRELEASED",
                "REPRODUCED_ON_SECOND_GB10",
            ):
                assert value in english
                assert value in chinese


def test_root_documents_have_complete_language_pairs() -> None:
    expected_switches = (
        README_SWITCH,
        SECURITY_SWITCH,
        VALIDATION_SWITCH,
    )
    for (english_path, chinese_path), expected_switch in zip(
        ROOT_PAIRS,
        expected_switches,
        strict=True,
    ):
        assert english_path.is_file()
        assert chinese_path.is_file()
        english = english_path.read_text(encoding="utf-8")
        chinese = chinese_path.read_text(encoding="utf-8")
        assert english.splitlines()[0] == expected_switch
        assert chinese.splitlines()[0] == expected_switch
        assert fenced_code_blocks(english) == fenced_code_blocks(chinese)


def test_reproduction_issue_forms_have_identical_contracts() -> None:
    english = issue_fields(Path(".github/ISSUE_TEMPLATE/reproduction.yml"))
    chinese = issue_fields(
        Path(".github/ISSUE_TEMPLATE/reproduction-zh-CN.yml")
    )
    assert set(english) == set(chinese) == {
        "release",
        "profile",
        "status",
        "hardware",
        "attachments",
        "observations",
        "safety",
    }
    for field_id in english:
        assert english[field_id]["type"] == chinese[field_id]["type"]
        assert english[field_id].get("validations") == chinese[field_id].get(
            "validations"
        )
        if english[field_id]["type"] == "dropdown":
            assert english[field_id]["attributes"]["options"] == (
                chinese[field_id]["attributes"]["options"]
            )


def test_readme_covers_the_complete_public_reproduction_contract() -> None:
    language_phrases = {
        Path("README.md"): (
            "Model weights are not included in the image",
            "device identity commitment",
        ),
        Path("README.zh-CN.md"): (
            "模型权重不在镜像中",
            "设备身份承诺",
        ),
    }
    shared = (
        "git clone https://github.com/Approaching-AI/qwen36-gb10-highspeed.git",
        "cd qwen36-gb10-highspeed",
        "./reproduce.sh cache-on --verify",
        "./reproduce.sh cache-off --verify",
        "--source auto",
        "--source huggingface",
        "--source modelscope",
        "ARM64",
        "NVIDIA GB10",
        "72,874,798,157",
        "REPRODUCED",
        "PERFORMANCE_PASS_BASELINE_DIVERGENCE",
        "NOT_REPRODUCED",
        "INVALID_RUN",
        "COMPATIBILITY_RUN",
        "REFERENCE_VALIDATED",
        "REPRODUCED_ON_SECOND_GB10",
        "QWEN36_POWER_SUPPLY_ATTESTED=1",
        "nvidia-container-cli",
        "STABLE_RELEASE",
    )
    for path, localized in language_phrases.items():
        readme = path.read_text(encoding="utf-8")
        for value in (*shared, *localized):
            assert value in readme
        assert "nvpmodel" not in readme


def test_private_validation_docs_define_the_unreleased_reference_workflow() -> None:
    private_validation = Path("docs/private-validation.md").read_text(
        encoding="utf-8"
    )
    for value in (
        "validate-private.sh",
        "--model-root",
        "PRIVATE_REFERENCE_VALIDATED",
        "UNRELEASED",
        "ModelScope",
        "不等于公开正式版本",
        "第二台",
        "tools/materialize_private_validation.py",
    ):
        assert value in private_validation


def test_public_docs_use_the_final_repository_identity() -> None:
    paths = [Path("README.md"), Path("docs/reproduction.md")]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    assert "qwen36-gb10-repro" not in combined
    assert "qwen36-gb10-highspeed" in combined


def test_every_local_markdown_link_resolves() -> None:
    markdown_files = [Path("README.md"), Path("SECURITY.md")]
    markdown_files.extend(sorted(Path("docs").glob("*.md")))
    for source in markdown_files:
        text = source.read_text(encoding="utf-8")
        for target in LOCAL_LINK_RE.findall(text):
            path_text = target.split("#", 1)[0]
            if not path_text:
                continue
            assert (source.parent / path_text).resolve().exists(), (
                source,
                target,
            )


def test_license_notice_and_legal_caveat_are_explicit() -> None:
    license_text = Path("LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("Apache License\nVersion 2.0, January 2004")
    notice = Path("NOTICE").read_text(encoding="utf-8")
    inventories = (
        Path("docs/en/licenses.md").read_text(encoding="utf-8"),
        Path("docs/zh-CN/licenses.md").read_text(encoding="utf-8"),
    )
    for licenses in inventories:
        for component in (
            "SGLang",
            "Triton Kernels",
            "Qwen3.6-35B-A3B",
            "Qwen3.6-35B-A3B-DFlash",
            "distro 1.9.0",
        ):
            assert component in notice
            assert component in licenses
        assert "LEGAL_REVIEW_REQUIRED" in licenses
        assert "42d3b34d588423cdae7ba8f53a8cf7789346a719" in licenses
        for value in (
            "reference/legal/dflash-review.yaml",
            "approved-upstream-download-only",
            "redistribution_allowed: false",
            "SBOM",
            "High/Critical",
        ):
            assert value in licenses


def test_methodology_and_source_build_boundaries_are_frozen() -> None:
    methodology = Path("docs/benchmark-methodology.md").read_text(
        encoding="utf-8"
    )
    for value in (
        "prompt_tokens / ttft_s",
        "(completion_tokens - 1) / decode_s",
        "三轮",
        "CV ≤ 3%",
        "±5%",
        "cold-cache",
        "cache-hit",
    ):
        assert value in methodology
    source_build = Path("docs/build-from-source.md").read_text(
        encoding="utf-8"
    )
    assert "必须重新认证" in source_build
    assert "digest" in source_build


def test_issue_form_requires_sanitized_reproduction_evidence() -> None:
    issue = yaml.safe_load(
        Path(".github/ISSUE_TEMPLATE/reproduction.yml").read_text(
            encoding="utf-8"
        )
    )
    fields = {
        item.get("id"): item
        for item in issue["body"]
        if isinstance(item, dict) and item.get("id")
    }
    for field_id in ("release", "profile", "status", "hardware", "attachments"):
        assert fields[field_id]["validations"]["required"] is True
    rendered = str(issue)
    for warning in (
        "model weights",
        "secrets",
        "server logs",
        "private network",
    ):
        assert warning in rendered


def test_public_docs_do_not_embed_mutable_images_or_private_placeholders() -> None:
    paths = [Path("README.md"), Path("SECURITY.md"), Path("NOTICE")]
    paths.extend(sorted(Path("docs").glob("*.md")))
    combined = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    assert not re.search(r"ghcr\.io/[^\s`]+:[A-Za-z0-9._-]+", combined)
    assert "/" + "home/" not in combined
    assert "/" + "Users/" not in combined


def test_stable_release_never_points_to_a_missing_lock() -> None:
    stable = Path("STABLE_RELEASE").read_text(encoding="utf-8").strip()
    if stable == "UNRELEASED":
        assert not Path("releases/v1.0.0/release-lock.yaml").exists()
        return
    assert (Path("releases") / stable / "release-lock.yaml").is_file()


def test_release_process_separates_candidate_build_from_tag_publish() -> None:
    process = Path("docs/release-process.md").read_text(encoding="utf-8")
    for value in (
        "candidate.yml",
        "release.yml",
        "gb10-candidate",
        "gb10-release",
        "UNRELEASED",
        "release-lock.yaml",
        "不重新构建",
        "两台",
        "reference/legal/dflash-review.yaml",
        "independent_physical_machine_attested",
        "device_identity_commitment_sha256",
        "每台机器自己的硬件指纹",
    ):
        assert value in process


def test_preflight_docs_bind_check_host_to_model_filesystem() -> None:
    reproduction = Path("docs/reproduction.md").read_text(encoding="utf-8")
    troubleshooting = Path("docs/troubleshooting.md").read_text(
        encoding="utf-8"
    )
    assert "qwen36-repro check-host --model-root" in reproduction
    assert "qwen36-repro check-host --model-root" in troubleshooting
