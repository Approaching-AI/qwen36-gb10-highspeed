# Qwen3.6 GB10 Bilingual Community Documentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver complete, equivalent English and Simplified Chinese community documentation while preserving the private-reference release boundary and upgrading the formal license inventory to lock both languages.

**Architecture:** Keep English as the GitHub-default entry point and pair it with complete `zh-CN` files. User guides live in symmetric `docs/en/` and `docs/zh-CN/` trees, while `docs/licenses.md` remains a tiny compatibility gateway for the existing NOTICE path. Contract tests enforce file pairing, navigation, executable code-block parity, local links, Issue-form field parity, and the three-file release license inventory.

**Tech Stack:** Markdown, GitHub Issue Forms YAML, Python 3.11+, pytest 9.1.1, GitHub Actions YAML, actionlint, Git/GitHub CLI.

---

## File structure

Files created:

```text
README.zh-CN.md
SECURITY.zh-CN.md
.github/ISSUE_TEMPLATE/reproduction-zh-CN.yml
validation/README.zh-CN.md
docs/en/benchmark-methodology.md
docs/en/build-from-source.md
docs/en/licenses.md
docs/en/private-validation.md
docs/en/release-process.md
docs/en/reproduction.md
docs/en/troubleshooting.md
docs/zh-CN/benchmark-methodology.md
docs/zh-CN/build-from-source.md
docs/zh-CN/licenses.md
docs/zh-CN/private-validation.md
docs/zh-CN/release-process.md
docs/zh-CN/reproduction.md
docs/zh-CN/troubleshooting.md
```

Files modified:

```text
README.md
SECURITY.md
.github/ISSUE_TEMPLATE/reproduction.yml
.github/workflows/candidate.yml
.github/workflows/release.yml
validation/README.md
docs/licenses.md
tools/materialize_release.py
tools/verify_final_release.py
tests/test_docs_contract.py
tests/test_materialize_release.py
tests/test_workflow_policy.py
```

Files deleted after their language-specific copies exist:

```text
docs/benchmark-methodology.md
docs/build-from-source.md
docs/private-validation.md
docs/release-process.md
docs/reproduction.md
docs/troubleshooting.md
```

Files that must remain byte-for-byte unchanged:

```text
NOTICE
container/licenses/NOTICE
container/source-manifest.txt
STABLE_RELEASE
validation/private-reference/20260714T134918Z-eb706d230c41/**
```

## Translation invariants

- The first non-empty line of every paired Markdown file is its language switch.
- English root navigation is `[English](README.md) | [简体中文](README.zh-CN.md)`; security and validation use their corresponding filenames.
- Guide navigation in English is `[English](filename.md) | [简体中文](../zh-CN/filename.md)`.
- Guide navigation in Chinese is `[English](../en/filename.md) | [简体中文](filename.md)`.
- Every fenced code block is byte-identical between a language pair and appears in the same order.
- Commands, paths, versions, hashes, state names, YAML keys, and model identifiers are never translated.
- English prose is complete natural English; Chinese prose remains complete natural Simplified Chinese. Neither side is a summary.
- English internal links stay in `docs/en/`; Chinese internal links stay in `docs/zh-CN/`.
- `PRIVATE_REFERENCE_VALIDATED`, `UNRELEASED`, Hugging Face-first / ModelScope-fallback behavior, DFlash legal review, and second-GB10 gating remain explicit in both languages.

### Task 1: Add the bilingual operational guides

**Files:**
- Create: `docs/en/reproduction.md`
- Create: `docs/en/troubleshooting.md`
- Create: `docs/en/private-validation.md`
- Create: `docs/zh-CN/reproduction.md`
- Create: `docs/zh-CN/troubleshooting.md`
- Create: `docs/zh-CN/private-validation.md`
- Modify: `tests/test_docs_contract.py`

- [ ] **Step 1: Add reusable language-pair helpers and a failing operational-guide test**

Add these definitions after `LOCAL_LINK_RE` in `tests/test_docs_contract.py`:

```python
OPERATIONAL_GUIDES = (
    "private-validation.md",
    "reproduction.md",
    "troubleshooting.md",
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
```

- [ ] **Step 2: Run the new test and verify it fails for the missing language trees**

Run:

```bash
.venv/bin/python -m pytest tests/test_docs_contract.py::test_operational_guides_have_complete_language_pairs -v
```

Expected: FAIL because `docs/en/private-validation.md` does not exist.

- [ ] **Step 3: Create the three Chinese operational guides with corrected navigation**

Use `apply_patch` to copy every paragraph and code block from the existing Chinese source documents, then add the language bar as line one. Preserve these link rewrites:

| Source | Chinese destination | Required root-link rewrite |
| --- | --- | --- |
| `docs/reproduction.md` | `docs/zh-CN/reproduction.md` | `../README.md` → `../../README.zh-CN.md`; `../SECURITY.md` → `../../SECURITY.zh-CN.md` |
| `docs/troubleshooting.md` | `docs/zh-CN/troubleshooting.md` | `../SECURITY.md` → `../../SECURITY.zh-CN.md` |
| `docs/private-validation.md` | `docs/zh-CN/private-validation.md` | no root link currently |

Do not delete the source files yet. Keep all same-directory guide links unchanged because their targets will exist in `docs/zh-CN/` by the end of Task 2.

- [ ] **Step 4: Create complete English translations of the three operational guides**

Use these section headings and translate every prose paragraph, list item, table label, warning, and link label. Copy fenced code blocks byte-for-byte from the Chinese pair.

```text
docs/en/reproduction.md
  # Complete Reproduction Guide
  ## 1. Select a Certifiable Release
  ## 2. Check the Host
  ## 3. Download Models and Run
  ## 4. Review and Re-verify Results
  ## 5. Share Evidence

docs/en/troubleshooting.md
  # Troubleshooting
  ## Host Checks Fail
  ## Hugging Face Download Times Out
  ## Insufficient Disk Space
  ## Cosign or Image Verification Fails
  ## Service Does Not Become Ready
  ## `INVALID_RUN`
  ## `NOT_REPRODUCED`
  ## Cache Results Look Unexpected

docs/en/private-validation.md
  # Private Reference-Machine Validation
  ## 1. Security Boundary
  ## 2. Run Both Profiles
  ## 3. Verify the Candidate Result
  ## 4. Materialize Sanitized Evidence for Commit
  ## 5. Move from Private Candidate to Public Release
```

English root links use `../../README.md` and `../../SECURITY.md`. Same-language guide links remain filename-only.

- [ ] **Step 5: Run the operational-guide test**

Run:

```bash
.venv/bin/python -m pytest tests/test_docs_contract.py::test_operational_guides_have_complete_language_pairs -v
```

Expected: PASS.

- [ ] **Step 6: Commit the operational guides**

```bash
git add docs/en docs/zh-CN tests/test_docs_contract.py
git commit -m "docs: add bilingual operational guides [skip ci]"
```

### Task 2: Add the bilingual technical, release, and license guides

**Files:**
- Create: `docs/en/benchmark-methodology.md`
- Create: `docs/en/build-from-source.md`
- Create: `docs/en/licenses.md`
- Create: `docs/en/release-process.md`
- Create: `docs/zh-CN/benchmark-methodology.md`
- Create: `docs/zh-CN/build-from-source.md`
- Create: `docs/zh-CN/licenses.md`
- Create: `docs/zh-CN/release-process.md`
- Modify: `tests/test_docs_contract.py`

- [ ] **Step 1: Add a failing test for the remaining four guide pairs**

Add:

```python
TECHNICAL_GUIDES = (
    "benchmark-methodology.md",
    "build-from-source.md",
    "licenses.md",
    "release-process.md",
)


def test_technical_guides_have_complete_language_pairs() -> None:
    for filename in TECHNICAL_GUIDES:
        english, chinese = assert_guide_pair(filename)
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
```

- [ ] **Step 2: Run the test and verify it fails**

Run:

```bash
.venv/bin/python -m pytest tests/test_docs_contract.py::test_technical_guides_have_complete_language_pairs -v
```

Expected: FAIL because `docs/en/benchmark-methodology.md` does not exist.

- [ ] **Step 3: Create the four Chinese technical guides**

Use `apply_patch` to copy the complete existing Chinese documents into `docs/zh-CN/`, add the correct line-one language bar, and preserve all code blocks, hashes, revisions, URLs, and status names. Do not delete the source documents yet.

- [ ] **Step 4: Create complete English translations with these exact section maps**

```text
docs/en/benchmark-methodology.md
  # Benchmark Methodology
  ## Frozen Scope
  ## Client Timing and Formulas
  ## Three Runs and Stability
  ## ±5% Decision

docs/en/build-from-source.md
  # Build the Runtime from Source
  ## Pinned Inputs
  ## Example
  ## Certification Boundary

docs/en/licenses.md
  # Third-Party Sources and License Inventory
  ## SGLang
  ## Pinned Base Runtime Image
  ## Triton Kernels
  ## Qwen3.6-35B-A3B
  ## Qwen3.6-35B-A3B-DFlash
  ## distro 1.9.0
  ## Repository Dependencies

docs/en/release-process.md
  # Candidate Build and Formal Release Process
  ## 1. Protected Environment
  ## Private Reference-Machine Candidate
  ## 2. Generate the Candidate Delivery
  ## 3. Reproduce on a Second GB10
  ## 4. Materialize the Final Directory
  ## 5. Create the Tag and Publish
```

Translate all prose, not just headings. Retain every legal caveat, upstream URL, revision, digest, file hash, benchmark formula, command, and YAML fragment exactly. Same-language links point to English peers.

- [ ] **Step 5: Run both guide-pair tests**

Run:

```bash
.venv/bin/python -m pytest \
  tests/test_docs_contract.py::test_operational_guides_have_complete_language_pairs \
  tests/test_docs_contract.py::test_technical_guides_have_complete_language_pairs -v
```

Expected: 2 passed.

- [ ] **Step 6: Commit the technical guides**

```bash
git add docs/en docs/zh-CN tests/test_docs_contract.py
git commit -m "docs: add bilingual technical guides [skip ci]"
```

### Task 3: Add bilingual repository entry points, security, validation, and Issue forms

**Files:**
- Create: `README.zh-CN.md`
- Create: `SECURITY.zh-CN.md`
- Create: `validation/README.zh-CN.md`
- Create: `.github/ISSUE_TEMPLATE/reproduction-zh-CN.yml`
- Modify: `README.md`
- Modify: `SECURITY.md`
- Modify: `validation/README.md`
- Modify: `.github/ISSUE_TEMPLATE/reproduction.yml`
- Modify: `tests/test_docs_contract.py`

- [ ] **Step 1: Add failing tests for root language pairs and Issue-form parity**

Add:

```python
README_SWITCH = "[English](README.md) | [简体中文](README.zh-CN.md)"
SECURITY_SWITCH = "[English](SECURITY.md) | [简体中文](SECURITY.zh-CN.md)"
VALIDATION_SWITCH = "[English](README.md) | [简体中文](README.zh-CN.md)"

ROOT_PAIRS = (
    (Path("README.md"), Path("README.zh-CN.md")),
    (Path("SECURITY.md"), Path("SECURITY.zh-CN.md")),
    (Path("validation/README.md"), Path("validation/README.zh-CN.md")),
)


def issue_fields(path: Path) -> dict[str, dict[str, object]]:
    issue = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        str(item["id"]): item
        for item in issue["body"]
        if isinstance(item, dict) and item.get("id")
    }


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
```

- [ ] **Step 2: Run both new tests and verify they fail**

Run:

```bash
.venv/bin/python -m pytest \
  tests/test_docs_contract.py::test_root_documents_have_complete_language_pairs \
  tests/test_docs_contract.py::test_reproduction_issue_forms_have_identical_contracts -v
```

Expected: 2 failures because the Chinese root files and Issue form do not exist.

- [ ] **Step 3: Create the complete Chinese root documents**

Use the current Chinese `README.md` and `SECURITY.md` as the complete source. Add the line-one language switches, write them to `README.zh-CN.md` and `SECURITY.zh-CN.md`, and apply these link rewrites:

```text
README.zh-CN.md:
  docs/reproduction.md           -> docs/zh-CN/reproduction.md
  docs/benchmark-methodology.md  -> docs/zh-CN/benchmark-methodology.md
  docs/build-from-source.md      -> docs/zh-CN/build-from-source.md
  docs/release-process.md        -> docs/zh-CN/release-process.md
  docs/private-validation.md     -> docs/zh-CN/private-validation.md
  docs/troubleshooting.md        -> docs/zh-CN/troubleshooting.md
  docs/licenses.md               -> docs/zh-CN/licenses.md
  SECURITY.md                    -> SECURITY.zh-CN.md

SECURITY.zh-CN.md:
  docs/troubleshooting.md        -> docs/zh-CN/troubleshooting.md
  docs/licenses.md               -> docs/zh-CN/licenses.md
```

Create `validation/README.zh-CN.md` as the complete Chinese equivalent of the English evidence boundary. It must state that evidence is sanitized, is not a public release, does not prove second-machine reproducibility, and forbids weights, image layers, logs, private identifiers, and credentials.

- [ ] **Step 4: Replace the root README and security policy with complete English versions**

Use these headings and translate every existing paragraph, list item, table cell, warning, and link label:

```text
README.md
  # Qwen3.6-35B-A3B on NVIDIA GB10
  ## Delivery Boundary
  ## Quick Start
  ## Profile Differences
  ## Acceptance Outcomes
  ## Documentation

SECURITY.md
  # Security Policy
  ## Supported Scope
  ## Report Vulnerabilities Privately
  ## Trust Boundary
```

English README links point to `docs/en/`; English SECURITY links point to `docs/en/`. Preserve all commands, hardware requirements, model byte counts, statuses, legal warnings, and the `UNRELEASED` explanation exactly. Add the validation language switch to the existing English validation README without changing its evidence rules.

- [ ] **Step 5: Create the Chinese Issue form with field-for-field parity**

Keep these IDs, dropdown values, validation flags, title prefix, and label unchanged:

```text
release
profile: cache-on | cache-off
status: REPRODUCED | PERFORMANCE_PASS_BASELINE_DIVERGENCE |
        NOT_REPRODUCED | INVALID_RUN | COMPATIBILITY_RUN
hardware
attachments
observations
safety
```

Translate `name`, `description`, field labels, explanatory prose, placeholders where appropriate, and safety statements into complete Simplified Chinese. Change the English form name to `Reproduction report (English)` and set the Chinese form name to `复现报告（简体中文）` so the GitHub chooser distinguishes them.

- [ ] **Step 6: Run the root and Issue tests**

Run:

```bash
.venv/bin/python -m pytest \
  tests/test_docs_contract.py::test_root_documents_have_complete_language_pairs \
  tests/test_docs_contract.py::test_reproduction_issue_forms_have_identical_contracts -v
```

Expected: 2 passed.

- [ ] **Step 7: Commit the bilingual entry points**

```bash
git add README.md README.zh-CN.md SECURITY.md SECURITY.zh-CN.md \
  validation/README.md validation/README.zh-CN.md \
  .github/ISSUE_TEMPLATE tests/test_docs_contract.py
git commit -m "docs: add bilingual repository entry points [skip ci]"
```

### Task 4: Upgrade the formal release license inventory

**Files:**
- Modify: `docs/licenses.md`
- Modify: `tools/materialize_release.py`
- Modify: `tools/verify_final_release.py`
- Modify: `.github/workflows/candidate.yml`
- Modify: `.github/workflows/release.yml`
- Modify: `tests/test_materialize_release.py`
- Modify: `tests/test_workflow_policy.py`

- [ ] **Step 1: Update materialization fixtures and add a failing bilingual-license test**

In `tests/test_materialize_release.py`, add `import re` with the standard-library imports, then replace the one-document setup with:

```python
for relative in (
    "docs/licenses.md",
    "docs/en/licenses.md",
    "docs/zh-CN/licenses.md",
):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"license inventory: {relative}\n", encoding="utf-8")
```

Change the request field to:

```python
"license_files": [
    "LICENSE",
    "NOTICE",
    "docs/licenses.md",
    "docs/en/licenses.md",
    "docs/zh-CN/licenses.md",
],
```

Replace the single-path negative test with:

```python
@pytest.mark.parametrize(
    "missing",
    (
        "docs/licenses.md",
        "docs/en/licenses.md",
        "docs/zh-CN/licenses.md",
    ),
)
def test_materialization_requires_complete_bilingual_license_inventory(
    tmp_path: Path,
    missing: str,
) -> None:
    tool = load_tool("materialize_release")
    root, request = make_request(tmp_path)
    data = yaml.safe_load(request.read_text(encoding="utf-8"))
    data["license_files"].remove(missing)
    _write_yaml(request, data)

    with pytest.raises(tool.MaterializationError, match=re.escape(missing)):
        tool.materialize_release(request, root, root / ".data/licenses")
```

- [ ] **Step 2: Update workflow-policy expectations before implementation**

Replace the candidate license-list assertion in `tests/test_workflow_policy.py` with:

```python
assert (
    '"license_files": ["LICENSE", "NOTICE", "docs/licenses.md", '
    '"docs/en/licenses.md", "docs/zh-CN/licenses.md"]'
) in rendered
```

Add a release allowlist assertion:

```python
release_rendered = Path(".github/workflows/release.yml").read_text(
    encoding="utf-8"
)
for value in (
    "docs/licenses.md",
    "docs/en/licenses.md",
    "docs/zh-CN/licenses.md",
):
    assert value in release_rendered
```

- [ ] **Step 3: Run the targeted tests and verify they fail against the old tools**

Run:

```bash
.venv/bin/python -m pytest \
  tests/test_materialize_release.py::test_materialization_requires_complete_bilingual_license_inventory \
  tests/test_workflow_policy.py::test_candidate_binds_supply_chain_and_first_machine_evidence -v
```

Expected: failures because the tools and workflow still require only `docs/licenses.md`.

- [ ] **Step 4: Require all three documentation paths in materialization**

Replace the required set in `tools/materialize_release.py` with:

```python
required = {
    "LICENSE",
    "NOTICE",
    "docs/licenses.md",
    "docs/en/licenses.md",
    "docs/zh-CN/licenses.md",
}
```

Keep the existing missing-file error construction so every missing path is named explicitly.

- [ ] **Step 5: Require the same inventory in final-release verification**

Replace the required subset and message in `tools/verify_final_release.py` with:

```python
required_licenses = {
    "LICENSE",
    "NOTICE",
    "docs/licenses.md",
    "docs/en/licenses.md",
    "docs/zh-CN/licenses.md",
}
licenses = provenance.get("licenses")
if not isinstance(licenses, list) or not required_licenses.issubset(
    {str(value) for value in licenses}
):
    raise FinalReleaseVerificationError(
        "release licenses must include LICENSE, NOTICE, the license gateway, "
        "and both language inventories"
    )
```

- [ ] **Step 6: Update candidate and release workflows**

In `.github/workflows/candidate.yml`, set:

```python
"license_files": ["LICENSE", "NOTICE", "docs/licenses.md", "docs/en/licenses.md", "docs/zh-CN/licenses.md"],
```

In the `.github/workflows/release.yml` case allowlist, use:

```bash
"releases/$RELEASE_VERSION/"*|reference/*|STABLE_RELEASE|docs/licenses.md|docs/en/licenses.md|docs/zh-CN/licenses.md)
```

- [ ] **Step 7: Replace the old full license document with a compatibility gateway**

Set `docs/licenses.md` to exactly:

```markdown
# License documentation / 许可证文档

[English](en/licenses.md) | [简体中文](zh-CN/licenses.md)

The complete third-party source and license inventory is available in English and Simplified Chinese. Both files are locked into every candidate and final release.

完整的第三方来源与许可证清单提供英文和简体中文版本。每个候选版本和正式版本都会同时锁定这两个文件。
```

Do not edit `NOTICE`, `container/licenses/NOTICE`, or `container/source-manifest.txt`.

- [ ] **Step 8: Run release-contract tests and actionlint**

Run:

```bash
.venv/bin/python -m pytest tests/test_materialize_release.py \
  tests/test_workflow_policy.py tests/test_verify_image.py -q
actionlint
```

Expected: all tests pass and actionlint exits 0.

- [ ] **Step 9: Commit the license contract migration**

```bash
git add docs/licenses.md tools/materialize_release.py tools/verify_final_release.py \
  .github/workflows/candidate.yml .github/workflows/release.yml \
  tests/test_materialize_release.py tests/test_workflow_policy.py
git commit -m "fix: require bilingual release license inventories [skip ci]"
```

### Task 5: Remove superseded root guides and complete the documentation contract

**Files:**
- Delete: `docs/benchmark-methodology.md`
- Delete: `docs/build-from-source.md`
- Delete: `docs/private-validation.md`
- Delete: `docs/release-process.md`
- Delete: `docs/reproduction.md`
- Delete: `docs/troubleshooting.md`
- Modify: `tests/test_docs_contract.py`

- [ ] **Step 1: Add complete guide-set and local-link tests**

Add:

```python
USER_GUIDES = frozenset(OPERATIONAL_GUIDES + TECHNICAL_GUIDES)


def public_markdown_files() -> list[Path]:
    paths = [
        Path("README.md"),
        Path("README.zh-CN.md"),
        Path("SECURITY.md"),
        Path("SECURITY.zh-CN.md"),
        Path("validation/README.md"),
        Path("validation/README.zh-CN.md"),
        Path("docs/licenses.md"),
    ]
    paths.extend(sorted(Path("docs/en").glob("*.md")))
    paths.extend(sorted(Path("docs/zh-CN").glob("*.md")))
    return paths


def test_bilingual_guide_file_sets_are_exact() -> None:
    assert {path.name for path in Path("docs/en").glob("*.md")} == USER_GUIDES
    assert {path.name for path in Path("docs/zh-CN").glob("*.md")} == USER_GUIDES
    assert {path.name for path in Path("docs").glob("*.md")} == {
        "licenses.md"
    }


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
```

Replace the old `test_every_local_markdown_link_resolves` rather than keeping overlapping link tests.

- [ ] **Step 2: Run the exact-set test and verify it fails while legacy files remain**

Run:

```bash
.venv/bin/python -m pytest tests/test_docs_contract.py::test_bilingual_guide_file_sets_are_exact -v
```

Expected: FAIL because the six superseded root-level guides still exist.

- [ ] **Step 3: Update all existing documentation-contract tests to language-specific paths**

Apply these path rules throughout `tests/test_docs_contract.py`:

```text
English public contract: docs/en/*.md
Chinese public contract: docs/zh-CN/*.md
License gateway only: docs/licenses.md
```

For natural-language assertions, check both files with language-specific phrases and preserve shared technical tokens in both. Required pairs are:

```python
("Model weights are not included in the image", "模型权重不在镜像中")
("three runs", "三轮")
("must be recertified", "必须重新认证")
("does not equal a formal public release", "不等于公开正式版本")
("without rebuilding", "不重新构建")
("two machines", "两台")
```

Update the mutable-image/private-placeholder scan to use `public_markdown_files()` plus `NOTICE`. Update repository identity, private validation, license, methodology, source-build, release-process, preflight, and troubleshooting tests so they read the correct English and Chinese paths.

- [ ] **Step 4: Delete the six superseded root guides using `apply_patch`**

Delete exactly the six files listed in this task. Keep `docs/licenses.md` as the compatibility gateway and keep `docs/superpowers/` unchanged.

- [ ] **Step 5: Run the complete documentation contract**

Run:

```bash
.venv/bin/python -m pytest tests/test_docs_contract.py -q
```

Expected: all documentation tests pass.

- [ ] **Step 6: Commit the completed document tree**

```bash
git add -A docs tests/test_docs_contract.py
git commit -m "test: enforce bilingual documentation parity [skip ci]"
```

### Task 6: Run final bilingual and repository verification

**Files:**
- Verify only; modify a translated document or test only if a gate identifies a concrete defect.

- [ ] **Step 1: Verify headings, language switches, and code-block parity**

Run:

```bash
.venv/bin/python -m pytest tests/test_docs_contract.py -v
```

Expected: all documentation contract tests pass with zero failures.

- [ ] **Step 2: Verify the complete Python test suite**

Run:

```bash
.venv/bin/python -m pytest -q
```

Expected: all tests pass with zero failures.

- [ ] **Step 3: Run compilation, public-tree, workflow, and whitespace gates**

Run:

```bash
.venv/bin/python -m compileall -q src tools benchmark
.venv/bin/python tools/scan_public_tree.py --root .
actionlint
git diff --check main...HEAD
test "$(cat STABLE_RELEASE)" = UNRELEASED
```

Expected: every command exits 0 and `STABLE_RELEASE` remains `UNRELEASED`.

- [ ] **Step 4: Prove runtime-image and reference evidence inputs did not change**

Run:

```bash
git diff --exit-code main...HEAD -- \
  NOTICE container/licenses/NOTICE container/source-manifest.txt \
  STABLE_RELEASE validation/private-reference
```

Expected: exit 0 with no diff.

- [ ] **Step 5: Audit the final file inventory and sensitive-data boundary**

Run:

```bash
git status --short
git diff --stat main...HEAD
find docs/en docs/zh-CN -maxdepth 1 -type f -name '*.md' -print | sort
```

Expected: clean worktree; seven files in each language directory; no model weights, image layers, raw logs, credentials, private addresses, or unreviewed machine identifiers.

- [ ] **Step 6: If verification required corrections, commit them**

Only when a gate produced a specific defect, patch that defect, rerun all commands from Steps 1–5, then commit:

```bash
git add -A
git commit -m "docs: complete bilingual delivery verification [skip ci]"
```

If no files changed, do not create an empty commit.

### Task 7: Push, review, merge, and verify the private GitHub delivery

**Files:**
- No repository content changes expected.

- [ ] **Step 1: Verify the branch head and private remote before publication**

Run:

```bash
git status --short --branch
git log --oneline main..HEAD
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  gh api repos/Approaching-AI/qwen36-gb10-highspeed \
  --jq '[.private,.visibility,.default_branch] | @tsv'
```

Expected: clean `docs/bilingual-delivery`; all intended commits listed; remote reports `true`, `private`, `main`.

- [ ] **Step 2: Push the documentation branch**

Run:

```bash
git push -u origin docs/bilingual-delivery
```

Expected: branch push succeeds. The repository push workflow is scoped to `main`, so this push consumes no hosted-runner job.

- [ ] **Step 3: Create the bilingual documentation PR**

Run:

```bash
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY gh pr create \
  --base main \
  --head docs/bilingual-delivery \
  --title "docs: add bilingual community documentation [skip ci]" \
  --body $'## Summary\n\n- add complete English and Simplified Chinese entry points and user guides\n- enforce bilingual navigation, code-block, link, and Issue-form parity\n- require both language license inventories in candidate and final releases\n\n## Verification\n\n- full pytest suite\n- compileall\n- public-tree sensitive-data scan\n- actionlint\n- unchanged runtime NOTICE, source manifest, stable-release state, and reference evidence'
```

Expected: a PR URL in the private repository.

- [ ] **Step 4: Review the exact PR diff and confirm no Actions run was created**

Run:

```bash
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY gh pr diff --name-only
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY gh pr view \
  --json headRefOid,mergeable,state,statusCheckRollup
```

Expected: only planned files appear; PR is open and mergeable; `statusCheckRollup` is empty because the head commit and PR title contain `[skip ci]`.

- [ ] **Step 5: Squash-merge with a skip marker and delete the remote branch**

Run:

```bash
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY gh pr merge \
  --squash \
  --delete-branch \
  --subject "docs: add bilingual community documentation [skip ci]"
```

Expected: PR is merged to `main`; the main commit message retains `[skip ci]`; remote feature branch is deleted.

- [ ] **Step 6: Synchronize local main and verify the remote result**

Run:

```bash
git switch main
git pull --ff-only origin main
local_head="$(git rev-parse HEAD)"
remote_head="$(env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  gh api repos/Approaching-AI/qwen36-gb10-highspeed/git/ref/heads/main \
  --jq .object.sha)"
test "$local_head" = "$remote_head"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  gh api 'repos/Approaching-AI/qwen36-gb10-highspeed/actions/runs?per_page=100' \
  --jq "[.workflow_runs[] | select(.head_sha == \"$remote_head\")] | length"
```

Expected: local and remote main SHAs match; workflow-run count for the merge commit is `0`.

- [ ] **Step 7: Run post-merge verification and remove the local feature branch**

Run:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python tools/scan_public_tree.py --root .
actionlint
if git show-ref --verify --quiet refs/heads/docs/bilingual-delivery; then
  git branch -d docs/bilingual-delivery
fi
git status --short --branch
```

Expected: all tests and scans pass; local feature branch is absent; `main` is clean and aligned with `origin/main`.
