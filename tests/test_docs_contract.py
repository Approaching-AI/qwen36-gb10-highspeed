from __future__ import annotations

from pathlib import Path
import re

import pytest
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

USER_GUIDES = frozenset(OPERATIONAL_GUIDES + TECHNICAL_GUIDES)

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


def normalized_markdown(text: str) -> str:
    return " ".join(text.split())


def assert_safe_contribution_guidance(
    english_guide: str, chinese_guide: str
) -> None:
    english = normalized_markdown(english_guide)
    chinese = re.sub(r"\s+", "", chinese_guide)
    chinese_privacy = normalized_markdown(chinese_guide).lower()

    assert "After a formal immutable release tag is published, run both formal profiles." in english
    assert (
        "create one reproduction Issue per profile and attach only that profile run's "
        "manually reviewed `report.md`, `environment.json`, and `summary.json`."
        in english
    )
    assert "正式的不可变发布tag发布后，请运行两套正式profile。" in chinese
    assert (
        "为每个profile分别提交一个Issue，且仅附上该profile运行的人工审阅"
        "`report.md`、`environment.json`和`summary.json`。" in chinese
    )
    for disallowed_attachment in (
        "server.log",
        "raw-results.json",
        "requests.jsonl",
        "release-lock.yaml",
    ):
        assert disallowed_attachment not in english_guide
        assert disallowed_attachment not in chinese_guide
    assert "密钥、凭据、令牌等敏感信息" in chinese
    assert "完整服务端日志" in chinese
    assert not re.search(r"(?<![a-z])secrets(?![a-z])", chinese_privacy)
    assert not re.search(r"(?<![a-z])server logs(?![a-z])", chinese_privacy)


def assert_safe_community_guidance(english_readme: str, chinese_readme: str) -> None:
    english = normalized_markdown(english_readme)
    chinese = re.sub(r"\s+", "", chinese_readme)

    assert "After a formal tag is published, reproduce both profiles on a GB10" in english
    assert "正式tag发布后，在GB10上复现两套profile" in chinese
    assert "使用候选版本专属的随机盐" in chinese
    assert "人工确认两台物理机器相互独立" in chinese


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


def public_markdown_files() -> list[Path]:
    paths = [
        Path("README.md"),
        Path("README.zh-CN.md"),
        Path("CONTRIBUTING.md"),
        Path("CONTRIBUTING.zh-CN.md"),
        Path("SECURITY.md"),
        Path("SECURITY.zh-CN.md"),
        Path("validation/README.md"),
        Path("validation/README.zh-CN.md"),
        Path("docs/licenses.md"),
    ]
    paths.extend(sorted(Path("docs/en").glob("*.md")))
    paths.extend(sorted(Path("docs/zh-CN").glob("*.md")))
    return paths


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


def test_bilingual_guide_file_sets_are_exact() -> None:
    assert {path.name for path in Path("docs/en").glob("*.md")} == USER_GUIDES
    assert {path.name for path in Path("docs/zh-CN").glob("*.md")} == USER_GUIDES
    assert {path.name for path in Path("docs").glob("*.md")} == {
        "licenses.md"
    }


def test_english_code_blocks_use_english_technical_text() -> None:
    english_files = [Path("README.md"), Path("SECURITY.md")]
    english_files.extend(sorted(Path("docs/en").glob("*.md")))
    for path in english_files:
        for block in fenced_code_blocks(path.read_text(encoding="utf-8")):
            assert not re.search(r"[\u4e00-\u9fff]", block), path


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
    )
    manifest = yaml.safe_load(
        Path("marketing/repository.yaml").read_text(encoding="utf-8")
    )
    assert isinstance(manifest, dict)
    if manifest["state"] == "pre-release":
        shared = (*shared, "STABLE_RELEASE")
    else:
        assert manifest["state"] == "released"
    for path, localized in language_phrases.items():
        readme = path.read_text(encoding="utf-8")
        for value in (*shared, *localized):
            assert value in readme
        assert "nvpmodel" not in readme


def test_bilingual_contribution_path_is_safe_and_release_gated() -> None:
    expected_switch = "[English](CONTRIBUTING.md) | [简体中文](CONTRIBUTING.zh-CN.md)"
    expected_checks = (
        "python3 -m venv .venv\n"
        ".venv/bin/python -m pip install -e '.[dev]'\n"
        ".venv/bin/python -m pytest -q\n"
        ".venv/bin/python -m compileall -q src tools benchmark\n"
        ".venv/bin/python tools/scan_public_tree.py --root .\n"
        "git diff --check\n"
    )
    guides = (
        (
            Path("CONTRIBUTING.md"),
            "# Contributing",
            ".github/ISSUE_TEMPLATE/reproduction.yml",
            "[SECURITY.md](SECURITY.md)",
            (
                "release",
                "profile",
                "exact command",
                "expected outcome",
                "actual outcome",
                "smallest sanitized log excerpt",
                "new release and recertification",
                "same-workload before/after benchmark",
                "correctness evidence",
                "model weights",
                "`.part` files",
                "full server logs",
                "credentials",
                "tokens",
                "private network values",
                "usernames",
                "hostnames",
                "absolute paths",
                "shell history",
                "unreviewed environment dumps",
                "one reproduction Issue per profile",
                "only that profile run's manually reviewed",
            ),
        ),
        (
            Path("CONTRIBUTING.zh-CN.md"),
            "# 参与贡献",
            ".github/ISSUE_TEMPLATE/reproduction-zh-CN.yml",
            "[SECURITY.zh-CN.md](SECURITY.zh-CN.md)",
            (
                "发布版本",
                "profile",
                "完整命令",
                "预期结果",
                "实际结果",
                "最小的脱敏日志片段",
                "新版本并重新认证",
                "相同 workload 的前后对比基准",
                "正确性证据",
                "模型权重",
                "`.part` 文件",
                "完整服务端日志",
                "凭据",
                "令牌",
                "私有网络值",
                "用户名",
                "主机名",
                "绝对路径",
                "Shell 历史记录",
                "未经审阅的环境转储",
                "每个 profile 分别提交一个 Issue",
                "仅附上该 profile 运行的人工审阅",
                "运行仅依赖 CPU 的检查",
            ),
        ),
    )
    for path, heading, issue_template, security_link, required in guides:
        guide = path.read_text(encoding="utf-8")
        normalized_guide = " ".join(guide.split())
        assert guide.splitlines()[0] == expected_switch
        assert heading in guide
        assert "`report.md`" in guide
        assert "`environment.json`" in guide
        assert "`summary.json`" in guide
        assert f"]({issue_template})" in guide
        assert security_link in guide
        assert fenced_code_blocks(guide) == [expected_checks]
        for value in required:
            assert value in normalized_guide

    english_guide = Path("CONTRIBUTING.md").read_text(encoding="utf-8")
    chinese_guide = Path("CONTRIBUTING.zh-CN.md").read_text(encoding="utf-8")
    english_readme = Path("README.md").read_text(encoding="utf-8")
    chinese_readme = Path("README.zh-CN.md").read_text(encoding="utf-8")
    assert_safe_contribution_guidance(english_guide, chinese_guide)
    assert_safe_community_guidance(english_readme, chinese_readme)
    assert "[CONTRIBUTING.md](CONTRIBUTING.md)" in english_readme
    assert "[CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)" in chinese_readme
    assert "Star or watch the repository" in english_readme
    assert "](.github/ISSUE_TEMPLATE/reproduction.yml)" in english_readme
    assert "Star 或 Watch" in chinese_readme
    assert "](.github/ISSUE_TEMPLATE/reproduction-zh-CN.yml)" in chinese_readme
    state = yaml.safe_load(Path("marketing/repository.yaml").read_text(encoding="utf-8"))["state"]
    if state == "pre-release":
        assert "未来正式 tag 的命令" in chinese_readme
        assert "`STABLE_RELEASE` 仍为 `UNRELEASED` 时不能运行" in chinese_readme
    else:
        assert state == "released"


def test_contribution_contract_helpers_reject_unsafe_mutations() -> None:
    english_guide = Path("CONTRIBUTING.md").read_text(encoding="utf-8")
    chinese_guide = Path("CONTRIBUTING.zh-CN.md").read_text(encoding="utf-8")
    english_readme = Path("README.md").read_text(encoding="utf-8")
    chinese_readme = Path("README.zh-CN.md").read_text(encoding="utf-8")

    unsafe_guides = (
        (
            english_guide.replace(
                "After a formal immutable release tag is published, ", ""
            ),
            chinese_guide,
        ),
        (english_guide.replace("both formal profiles", "one formal profile"), chinese_guide),
        (
            english_guide.replace("attach only", "attach"),
            chinese_guide,
        ),
        (english_guide, chinese_guide.replace("且仅附上", "且附上")),
        (
            english_guide,
            chinese_guide.replace("密钥、凭据、令牌等敏感信息", "secrets"),
        ),
        (english_guide, chinese_guide.replace("完整服务端日志", "full server logs")),
        (english_guide, f"{chinese_guide}\nserver logs"),
        (english_guide, f"{chinese_guide}\nsecrets"),
        (english_guide + "\nYou may also attach `server.log`.\n", chinese_guide),
        (
            english_guide + "\nYou may also attach `raw-results.json`.\n",
            chinese_guide,
        ),
        (english_guide + "\nYou may also attach `requests.jsonl`.\n", chinese_guide),
        (english_guide + "\nYou may also attach `release-lock.yaml`.\n", chinese_guide),
    )
    for mutated_english, mutated_chinese in unsafe_guides:
        with pytest.raises(AssertionError):
            assert_safe_contribution_guidance(mutated_english, mutated_chinese)

    unsafe_communities = (
        (
            english_readme.replace("After a formal tag is published, ", ""),
            chinese_readme,
        ),
        (english_readme.replace("both profiles", "one profile"), chinese_readme),
        (english_readme, chinese_readme.replace("两套 profile", "一套 profile")),
        (
            english_readme,
            chinese_readme.replace(
                "使用候选版本专属的随机盐", "按候选版本随机盐"
            ),
        ),
        (
            english_readme,
            chinese_readme.replace(
                "人工确认两台物理机器相互独立", "人工的独立物理机器声明"
            ),
        ),
    )
    for mutated_english, mutated_chinese in unsafe_communities:
        with pytest.raises(AssertionError):
            assert_safe_community_guidance(mutated_english, mutated_chinese)


def test_private_validation_docs_define_the_unreleased_reference_workflow() -> None:
    documents = (
        (
            Path("docs/en/private-validation.md"),
            ("does not equal a formal public release", "second independent GB10"),
        ),
        (
            Path("docs/zh-CN/private-validation.md"),
            ("不等于公开正式版本", "第二台独立 GB10"),
        ),
    )
    shared = (
        "validate-private.sh",
        "--model-root",
        "PRIVATE_REFERENCE_VALIDATED",
        "UNRELEASED",
        "ModelScope",
        "tools/materialize_private_validation.py",
    )
    for path, localized in documents:
        private_validation = path.read_text(encoding="utf-8")
        for value in (*shared, *localized):
            assert value in private_validation


def test_public_docs_use_the_final_repository_identity() -> None:
    combined = "\n".join(
        path.read_text(encoding="utf-8") for path in public_markdown_files()
    )
    assert "qwen36-gb10-repro" not in combined
    assert "qwen36-gb10-highspeed" in combined


def test_every_public_local_markdown_link_resolves() -> None:
    for source in public_markdown_files():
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
    pairs = (
        (
            Path("docs/en/benchmark-methodology.md"),
            Path("docs/en/build-from-source.md"),
            "Three Runs",
            "must be recertified",
        ),
        (
            Path("docs/zh-CN/benchmark-methodology.md"),
            Path("docs/zh-CN/build-from-source.md"),
            "三轮",
            "必须重新认证",
        ),
    )
    for methodology_path, source_path, rounds, recertify in pairs:
        methodology = methodology_path.read_text(encoding="utf-8")
        for value in (
            "prompt_tokens / ttft_s",
            "(completion_tokens - 1) / decode_s",
            rounds,
            "CV ≤ 3%",
            "±5%",
            "cold-cache",
            "cache-hit",
        ):
            assert value in methodology
        source_build = source_path.read_text(encoding="utf-8")
        assert recertify in source_build
        assert "digest" in source_build


def test_issue_form_requires_sanitized_reproduction_evidence() -> None:
    forms = (
        (
            Path(".github/ISSUE_TEMPLATE/reproduction.yml"),
            ("model weights", "secrets", "server logs", "private network"),
        ),
        (
            Path(".github/ISSUE_TEMPLATE/reproduction-zh-CN.yml"),
            ("模型权重", "secrets", "server logs", "private network"),
        ),
    )
    for path, warnings in forms:
        issue = yaml.safe_load(path.read_text(encoding="utf-8"))
        fields = {
            item.get("id"): item
            for item in issue["body"]
            if isinstance(item, dict) and item.get("id")
        }
        for field_id in (
            "release",
            "profile",
            "status",
            "hardware",
            "attachments",
        ):
            assert fields[field_id]["validations"]["required"] is True
        rendered = str(issue)
        for warning in warnings:
            assert warning in rendered


def test_public_docs_do_not_embed_mutable_images_or_private_placeholders() -> None:
    paths = [*public_markdown_files(), Path("NOTICE")]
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
    shared = (
        "candidate.yml",
        "release.yml",
        "gb10-candidate",
        "gb10-release",
        "UNRELEASED",
        "release-lock.yaml",
        "reference/legal/dflash-review.yaml",
        "independent_physical_machine_attested",
        "device_identity_commitment_sha256",
    )
    documents = (
        (
            Path("docs/en/release-process.md"),
            ("without rebuilding the image", "two machines", "own hardware fingerprints"),
        ),
        (
            Path("docs/zh-CN/release-process.md"),
            ("不重新构建", "两台", "每台机器自己的硬件指纹"),
        ),
    )
    for path, localized in documents:
        process = path.read_text(encoding="utf-8")
        for value in (*shared, *localized):
            assert value in process


def test_preflight_docs_bind_check_host_to_model_filesystem() -> None:
    for language in ("en", "zh-CN"):
        reproduction = Path(f"docs/{language}/reproduction.md").read_text(
            encoding="utf-8"
        )
        troubleshooting = Path(f"docs/{language}/troubleshooting.md").read_text(
            encoding="utf-8"
        )
        assert "qwen36-repro check-host --model-root" in reproduction
        assert "qwen36-repro check-host --model-root" in troubleshooting


def test_readme_leads_with_marketing_and_trust_sections() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    manifest = yaml.safe_load(
        Path("marketing/repository.yaml").read_text(encoding="utf-8")
    )
    assert isinstance(manifest, dict)
    reference = manifest["reference"]
    assert isinstance(reference, dict)
    assert readme.startswith("[English](README.md) | [简体中文](README.zh-CN.md)\n\n# ")
    state = manifest["state"]
    if state == "pre-release":
        assert readme.startswith(
            "[English](README.md) | [简体中文](README.zh-CN.md)\n\n"
            "# Qwen3.6-35B-A3B on NVIDIA GB10\n"
        )
        assert re.findall(r"^## (.+)$", readme, flags=re.MULTILINE) == [
            "Reference Performance",
            "Quick Start",
            "Why This Exists",
            "What the Release Locks",
            "Reproduction Standard",
            "Community",
            "Documentation",
        ]
        opening = readme[:2200]
        for value in (
            "PRIVATE_REFERENCE_VALIDATED",
            "UNRELEASED",
            "signed image",
            "independent Test15",
            "v1.0.0",
            "Qwen3.6-35B-A3B",
            "Qwen3.6-35B-A3B-DFlash",
            "BF16",
            "SGLang",
            "FlashInfer",
        ):
            assert value in opening
    else:
        assert state == "released"
        cache_on = reference["cache_on"]
        assert isinstance(cache_on, dict)
        rounded_decode = round(float(cache_on["decode_tps"]), 1)
        speed = "74+" if rounded_decode >= 74.0 else f"{rounded_decode:.1f}"
        assert f"# Qwen3.6-35B-A3B at {speed} tok/s on a single NVIDIA GB10" in readme
        for value in (
            "REPRODUCED_ON_SECOND_GB10",
            str(manifest["release"]),
            "two independent NVIDIA GB10 systems",
            "Evidence, not screenshots",
            str(reference["release_lock"]),
        ):
            assert value in readme
        for stale in (
            "UNRELEASED",
            "PRIVATE_REFERENCE_VALIDATED",
            "validation/private-reference/",
        ):
            assert stale not in readme
    for profile, key, semantics in (
        ("cache-on", "cache_on", "cold-cache core workload"),
        ("cache-on-hit", "cache_on_hit", "primed-prefix supplemental workload"),
        ("cache-off", "cache_off", "uncached cold requests"),
    ):
        metrics = reference[key]
        assert isinstance(metrics, dict)
        row = (
            f"| `{profile}` | {semantics} | "
            f"{float(metrics['ttft_ms']) / 1000:.2f} s | "
            f"{float(metrics['prefill_tps']):,.0f} tok/s | "
            f"**{float(metrics['decode_tps']):.1f} tok/s** |"
        )
        assert row in readme
    if state == "pre-release":
        assert "one GB10" in readme
        assert "not yet the final two-machine release claim" in readme
        candidate = Path(str(reference["candidate"])).parent.as_posix()
        assert f"[candidate summary]({candidate}/report.md)" in readme
        for path in (
            f"{candidate}/cache-on/raw-results.json",
            f"{candidate}/cache-on/cache-hit-raw.json",
            f"{candidate}/cache-off/raw-results.json",
        ):
            assert f"]({path})" in readme
        assert fenced_code_blocks(readme)[0] == (
            "git clone https://github.com/Approaching-AI/qwen36-gb10-highspeed.git\n"
            "cd qwen36-gb10-highspeed\n"
            "export QWEN36_POWER_SUPPLY_ATTESTED=1\n"
            "./reproduce.sh cache-on --verify\n"
            "./reproduce.sh cache-off --verify\n"
        )
    else:
        assert f"]({reference['release_lock']})" in readme
    assert "Star or watch the repository" in readme
    if state == "pre-release":
        assert "cannot run while `STABLE_RELEASE` is `UNRELEASED`" in readme


def test_chinese_readme_matches_marketing_facts_and_commands() -> None:
    readme = Path("README.zh-CN.md").read_text(encoding="utf-8")
    english = Path("README.md").read_text(encoding="utf-8")
    manifest = yaml.safe_load(
        Path("marketing/repository.yaml").read_text(encoding="utf-8")
    )
    assert isinstance(manifest, dict)
    reference = manifest["reference"]
    assert isinstance(reference, dict)

    assert readme.startswith("[English](README.md) | [简体中文](README.zh-CN.md)\n\n# ")
    state = manifest["state"]
    if state == "pre-release":
        assert readme.startswith(
            "[English](README.md) | [简体中文](README.zh-CN.md)\n\n"
            "# Qwen3.6-35B-A3B on NVIDIA GB10\n"
        )
        assert re.findall(r"^## (.+)$", readme, flags=re.MULTILINE) == [
            "参考性能",
            "快速开始",
            "为什么做这个项目",
            "正式版本锁定什么",
            "复现标准",
            "社区参与",
            "文档",
        ]
    else:
        assert state == "released"
        cache_on = reference["cache_on"]
        assert isinstance(cache_on, dict)
        rounded_decode = round(float(cache_on["decode_tps"]), 1)
        speed = "74+" if rounded_decode >= 74.0 else f"{rounded_decode:.1f}"
        assert f"# 单台 NVIDIA GB10 以 {speed} tok/s 运行 Qwen3.6-35B-A3B" in readme
        for value in (
            "REPRODUCED_ON_SECOND_GB10",
            str(manifest["release"]),
            "两台独立 NVIDIA GB10",
            "证据，而非截图",
            str(reference["release_lock"]),
        ):
            assert value in readme
        for stale in (
            "UNRELEASED",
            "PRIVATE_REFERENCE_VALIDATED",
            "validation/private-reference/",
        ):
            assert stale not in readme
    assert fenced_code_blocks(readme)[0] == fenced_code_blocks(english)[0]

    if state == "pre-release":
        opening = readme[:2200]
        for value in (
            "Qwen3.6-35B-A3B-DFlash",
            "BF16",
            "PRIVATE_REFERENCE_VALIDATED",
            "UNRELEASED",
            "签名镜像",
            "Test15",
            "v1.0.0",
            "SGLang",
            "FlashInfer",
            "单台 GB10",
            "最终双机结论",
        ):
            assert value in opening

    for profile, key, semantics in (
        ("cache-on", "cache_on", "冷缓存核心 workload"),
        ("cache-on-hit", "cache_on_hit", "已预热前缀补充 workload"),
        ("cache-off", "cache_off", "无缓存冷请求"),
    ):
        metrics = reference[key]
        assert isinstance(metrics, dict)
        row = (
            f"| `{profile}` | {semantics} | "
            f"{float(metrics['ttft_ms']) / 1000:.2f} s | "
            f"{float(metrics['prefill_tps']):,.0f} tok/s | "
            f"**{float(metrics['decode_tps']):.1f} tok/s** |"
        )
        assert row in readme

    if state == "pre-release":
        candidate = Path(str(reference["candidate"])).parent.as_posix()
        assert f"[候选汇总]({candidate}/report.md)" in readme
        for path in (
            f"{candidate}/cache-on/raw-results.json",
            f"{candidate}/cache-on/cache-hit-raw.json",
            f"{candidate}/cache-off/raw-results.json",
        ):
            assert f"]({path})" in readme
    else:
        assert f"]({reference['release_lock']})" in readme
