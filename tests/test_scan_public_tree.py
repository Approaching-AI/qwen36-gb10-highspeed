from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def load_scanner():
    path = Path("tools/scan_public_tree.py")
    spec = importlib.util.spec_from_file_location("public_tree_scanner", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_scan_accepts_small_public_text(tmp_path: Path) -> None:
    scanner = load_scanner()
    (tmp_path / "README.md").write_text("public documentation\n", encoding="utf-8")
    assert scanner.find_violations(tmp_path) == []


def test_scan_rejects_private_network_value_and_model_weight(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    private_ip = "10" + ".20.30.40"
    (tmp_path / "config.txt").write_text(
        "internal=" + private_ip + "\n",
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"not really a model")

    violations = scanner.find_violations(tmp_path)

    assert any("private IPv4" in item for item in violations)
    assert any("model weight" in item for item in violations)


def test_scan_rejects_symlink_leaving_repository(tmp_path: Path) -> None:
    scanner = load_scanner()
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    (tmp_path / "escape").symlink_to(outside)

    violations = scanner.find_violations(tmp_path)

    assert any("symlink leaves repository" in item for item in violations)


def test_scan_rejects_secret_patterns_home_paths_and_large_files(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    scanner.MAX_PUBLIC_FILE_BYTES = 100
    fake_token = "ghp" + "_abcdefghijklmnopqrst"
    private_home = "/" + "home/privateuser/models"
    fake_password = "pass" + "word=not-a-placeholder"
    (tmp_path / "secrets.txt").write_text(
        f"{fake_password}\n{fake_token}\n{private_home}\n",
        encoding="utf-8",
    )
    (tmp_path / "large.txt").write_text("x" * 101, encoding="utf-8")

    violations = scanner.find_violations(
        tmp_path,
        forbidden_values=("privateuser",),
    )

    assert any("shell password" in item for item in violations)
    assert any("access token" in item for item in violations)
    assert any("private home path" in item for item in violations)
    assert any("forbidden private value" in item for item in violations)
    assert any("file exceeds" in item for item in violations)


def test_scan_distinguishes_hugging_face_tokens_from_python_identifiers(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    (tmp_path / "source.py").write_text(
        "from sglang.srt." + "hf_transformers_utils import get_config\n",
        encoding="utf-8",
    )
    (tmp_path / "leaked.txt").write_text(
        "hf" + "_abcdefghijklmnopqrstuvwxyz\n",
        encoding="utf-8",
    )

    violations = scanner.find_violations(tmp_path)

    assert not any("source.py: access token" in item for item in violations)
    assert any("leaked.txt: access token" in item for item in violations)


def test_scan_does_not_mistake_firmware_version_for_private_ip(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    (tmp_path / "hardware.yaml").write_text(
        "firmware: 96.10.00.00.01\n",
        encoding="utf-8",
    )

    assert scanner.find_violations(tmp_path) == []


def test_scan_rejects_private_ip_followed_by_sentence_punctuation(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    private_ip = "192" + ".168.120.98"
    (tmp_path / "notes.md").write_text(
        f"Do not publish server {private_ip}.\n",
        encoding="utf-8",
    )

    assert any(
        "private IPv4" in item for item in scanner.find_violations(tmp_path)
    )


def test_scan_accepts_spdx_package_version_that_looks_like_private_ip(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    sbom = tmp_path / "releases/v1.0.0/evidence/sbom.spdx.json"
    sbom.parent.mkdir(parents=True)
    curand_version = "10" + ".4.0.35"
    sbom.write_text(
        (
            '{"spdxVersion":"SPDX-2.3","packages":['
            f'{{"name":"nvidia-curand","versionInfo":"{curand_version}",'
            '"externalRefs":[{"referenceType":"purl",'
            f'"referenceLocator":"pkg:pypi/nvidia-curand@{curand_version}"'
            "}]}]}"
        ),
        encoding="utf-8",
    )

    assert scanner.find_violations(tmp_path) == []


def test_scan_allows_larger_machine_generated_release_evidence(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    scanner.MAX_PUBLIC_FILE_BYTES = 100
    scanner.MAX_RELEASE_EVIDENCE_BYTES = 1_000
    report = tmp_path / "releases/v1.0.0/evidence/vulnerability-report.json"
    report.parent.mkdir(parents=True)
    report.write_text(
        '{"matches":[],"ignoredMatches":[],"padding":"'
        + ("x" * 120)
        + '"}',
        encoding="utf-8",
    )

    assert scanner.find_violations(tmp_path) == []


def test_scan_allows_content_addressed_large_release_evidence(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    scanner.MAX_PUBLIC_FILE_BYTES = 100
    scanner.MAX_RELEASE_EVIDENCE_BYTES = 1_000
    digest = "a" * 64
    report = (
        tmp_path
        / "releases/v1.0.0/evidence"
        / f"{digest}-vulnerability-report.json"
    )
    report.parent.mkdir(parents=True)
    report.write_text(
        '{"matches":[],"ignoredMatches":[],"padding":"'
        + ("x" * 120)
        + '"}',
        encoding="utf-8",
    )

    assert scanner.find_violations(tmp_path) == []


def test_scan_structurally_checks_content_addressed_sbom(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    digest = "b" * 64
    sbom = (
        tmp_path
        / "releases/v1.0.0/evidence"
        / f"{digest}-sbom.spdx.json"
    )
    sbom.parent.mkdir(parents=True)
    curand_version = "10" + ".4.0.35"
    sbom.write_text(
        (
            '{"spdxVersion":"SPDX-2.3","packages":['
            f'{{"name":"nvidia-curand","versionInfo":"{curand_version}",'
            '"externalRefs":[{"referenceType":"purl",'
            f'"referenceLocator":"pkg:pypi/nvidia-curand@{curand_version}"'
            "}]}]}"
        ),
        encoding="utf-8",
    )

    assert scanner.find_violations(tmp_path) == []


def test_scan_rejects_generated_private_validation_directory(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    generated = tmp_path / ".data" / "private-runs"
    generated.mkdir(parents=True)
    (generated / "candidate.json").write_text(
        "{}\n",
        encoding="utf-8",
    )

    violations = scanner.find_violations(tmp_path)

    assert any(
        "generated private validation directory" in item
        for item in violations
    )
