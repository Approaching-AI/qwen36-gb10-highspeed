from __future__ import annotations

from pathlib import Path
import re

import yaml


ACTION_SHA_RE = re.compile(r"^[^@]+@[0-9a-f]{40}$")


def load_workflow(name: str) -> dict[str, object]:
    path = Path(".github/workflows") / name
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def _labels(job: dict[str, object]) -> list[str]:
    value = job["runs-on"]
    return value if isinstance(value, list) else [str(value)]


def _steps(workflow: dict[str, object]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for job in workflow["jobs"].values():  # type: ignore[union-attr]
        result.extend(job.get("steps", []))
    return result


def test_public_ci_is_cpu_only_read_only_and_complete() -> None:
    workflow = load_workflow("ci.yml")
    triggers = workflow["on"]
    assert "pull_request" in triggers
    assert workflow["permissions"] == {"contents": "read"}
    for job in workflow["jobs"].values():
        labels = {label.lower() for label in _labels(job)}
        assert "self-hosted" not in labels
        assert "gb10" not in labels
        assert any(label.startswith("ubuntu-") for label in labels)
        assert int(job["timeout-minutes"]) > 0

    rendered = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    for command in (
        "pip install -e '.[dev]'",
        "pytest -q",
        "compileall -q src tools benchmark",
        "tools/scan_public_tree.py --root .",
        "git diff --check",
    ):
        assert command in rendered
    lowered = rendered.lower()
    assert "docker login" not in lowered
    assert "huggingface.co" not in lowered
    assert "modelscope.cn" not in lowered


def test_pull_requests_can_never_select_the_gb10_runner() -> None:
    for filename in ("ci.yml", "candidate.yml", "release.yml"):
        workflow = load_workflow(filename)
        triggers = workflow["on"]
        if "pull_request" not in triggers and "pull_request_target" not in triggers:
            continue
        for job in workflow["jobs"].values():
            labels = {label.lower() for label in _labels(job)}
            assert labels.isdisjoint({"self-hosted", "gb10"})


def test_candidate_is_manual_protected_and_runs_only_on_gb10() -> None:
    workflow = load_workflow("candidate.yml")
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["permissions"] == {
        "contents": "read",
        "packages": "write",
        "id-token": "write",
        "attestations": "write",
    }
    assert workflow["concurrency"] == {
        "group": "qwen36-gb10-candidate",
        "cancel-in-progress": "false",
    }
    power_input = workflow["on"]["workflow_dispatch"]["inputs"][
        "power_supply_attested"
    ]
    assert power_input["type"] == "boolean"
    assert power_input["required"] == "true"
    machine_input = workflow["on"]["workflow_dispatch"]["inputs"][
        "independent_physical_machine_attested"
    ]
    assert machine_input["type"] == "boolean"
    assert machine_input["required"] == "true"
    for job in workflow["jobs"].values():
        assert _labels(job) == ["self-hosted", "linux", "ARM64", "gb10"]
        assert job["environment"] == "gb10-candidate"
        assert int(job["timeout-minutes"]) > 0


def test_candidate_uses_a_lowercase_oci_repository_name() -> None:
    workflow = load_workflow("candidate.yml")
    candidate = workflow["jobs"]["candidate"]

    assert candidate["env"]["IMAGE_REF"] == (
        "ghcr.io/approaching-ai/qwen36-gb10"
    )
    assert candidate["env"]["GRYPE_DB_CACHE_DIR"] == (
        "/tmp/qwen36-grype-db"
    )


def test_container_applies_hash_pinned_security_upgrades() -> None:
    dockerfile = Path("container/Dockerfile").read_text(encoding="utf-8")
    requirements = Path("container/security-requirements.txt").read_text(
        encoding="utf-8"
    )

    for requirement in (
        "pillow==12.3.0",
        "python-multipart==0.0.32",
        "starlette==1.3.1",
        "pyasn1==0.6.4",
    ):
        assert requirement in requirements
    for unused_media_requirement in (
        "opencv-python-headless",
        "av==",
        "decord2",
    ):
        assert unused_media_requirement not in requirements
    assert requirements.count("--hash=sha256:") == 4
    assert "COPY security-requirements.txt" in dockerfile
    assert "--require-hashes" in dockerfile
    assert "--no-deps" in dockerfile
    assert "--find-links /opt/qwen36/source/vendor/security" not in dockerfile
    assert "dpkg --install" in dockerfile
    assert (
        "https://ports.ubuntu.com/ubuntu-ports/pool/main/o/openssl/"
        "openssl_3.0.13-0ubuntu3.11_arm64.deb"
    ) in dockerfile
    assert (
        "https://ports.ubuntu.com/ubuntu-ports/pool/main/o/openssl/"
        "libssl3t64_3.0.13-0ubuntu3.11_arm64.deb"
    ) in dockerfile
    assert "sha256sum --check --strict" in dockerfile
    assert "datamodel-code-generator" in dockerfile
    assert "opencv-python-headless" in dockerfile
    assert "decord2" in dockerfile
    assert "relink_ffmpeg.py" not in dockerfile


def test_candidate_reuses_the_native_docker_builder() -> None:
    workflow = load_workflow("candidate.yml")
    candidate = workflow["jobs"]["candidate"]
    setup = next(
        step
        for step in candidate["steps"]
        if step["name"] == "Set up Buildx"
    )

    assert "BUILDKIT_HTTP_PROXY" not in candidate["env"]
    assert "BUILDKIT_HTTPS_PROXY" not in candidate["env"]
    assert "BUILDKIT_NO_PROXY" not in candidate["env"]
    assert setup["with"] == {"driver": "docker"}


def test_candidate_scopes_proxy_to_build_only() -> None:
    workflow = load_workflow("candidate.yml")
    candidate = workflow["jobs"]["candidate"]
    image_build = next(
        step
        for step in candidate["steps"]
        if step["name"] == "Build and push ARM64 candidate image"
    )

    assert "HTTP_PROXY" not in candidate["env"]
    assert "HTTPS_PROXY" not in candidate["env"]
    assert "NO_PROXY" not in candidate["env"]
    build_args = image_build["with"]["build-args"]
    assert image_build["with"]["network"] == "host"
    assert "HTTP_PROXY=${{ vars.QWEN36_DOWNLOAD_HTTP_PROXY }}" in build_args
    assert "HTTPS_PROXY=${{ vars.QWEN36_DOWNLOAD_HTTPS_PROXY }}" in build_args
    assert "NO_PROXY=${{ vars.QWEN36_DOWNLOAD_NO_PROXY }}" in build_args


def test_candidate_reuses_only_a_checksum_verified_preinstalled_cosign() -> None:
    workflow = load_workflow("candidate.yml")
    steps = workflow["jobs"]["candidate"]["steps"]
    probe = next(
        step
        for step in steps
        if step["name"] == "Use verified preinstalled Cosign"
    )
    installer = next(
        step for step in steps if step["name"] == "Install Cosign"
    )

    assert probe["id"] == "cosign"
    assert probe["env"]["COSIGN_SHA256"] == (
        "bedac92e8c3729864e13d4a17048007cfafa79d5deca993a43a90ffe018ef2b8"
    )
    assert '$HOME/.local/bin/cosign' in probe["run"]
    assert 'sha256sum "$cosign_path"' in probe["run"]
    assert '"$GITHUB_PATH"' in probe["run"]
    assert installer["if"] == (
        "steps.cosign.outputs.available != 'true'"
    )
    assert installer["with"]["cosign-release"] == "v3.0.6"


def test_release_uses_the_same_bundle_capable_cosign_version() -> None:
    steps = _steps(load_workflow("release.yml"))
    installer = next(
        step for step in steps if step["name"] == "Install Cosign"
    )

    assert installer["with"]["cosign-release"] == "v3.0.6"


def test_final_release_is_tag_only_and_never_uses_the_gb10_runner() -> None:
    workflow = load_workflow("release.yml")
    triggers = workflow["on"]
    assert set(triggers) == {"push"}
    assert set(triggers["push"]) == {"tags"}
    assert triggers["push"]["tags"]
    assert all(tag.startswith("v") for tag in triggers["push"]["tags"])
    assert workflow["permissions"] == {
        "contents": "write",
        "packages": "read",
        "attestations": "read",
    }
    assert workflow["concurrency"] == {
        "group": "qwen36-final-release-${{ github.ref_name }}",
        "cancel-in-progress": "false",
    }
    for job in workflow["jobs"].values():
        labels = {label.lower() for label in _labels(job)}
        assert labels.isdisjoint({"self-hosted", "gb10"})
        assert any(label.startswith("ubuntu-") for label in labels)
        assert job["environment"] == "gb10-release"
        assert int(job["timeout-minutes"]) > 0


def test_candidate_builds_signs_verifies_local_models_and_benchmarks_in_order() -> None:
    workflow = load_workflow("candidate.yml")
    steps = _steps(workflow)
    names = [step["name"] for step in steps]
    expected_order = [
        "Validate public source",
        "Record strict hardware fingerprint",
        "Log in to GHCR",
        "Build and push ARM64 candidate image",
        "Sign image with keyless OIDC",
        "Generate SPDX SBOM",
        "Scan image vulnerabilities",
        "Attest build provenance",
        "Preserve provenance bundle",
        "Verify and pull signed digest",
        "Record local model manifests",
        "Capture cache-on host state",
        "Benchmark cache-on",
        "Capture cache-off host state",
        "Benchmark cache-off",
        "Reverify local model manifests",
        "Record first-machine certification",
        "Materialize immutable candidate",
        "Package candidate handoff",
        "Upload candidate handoff",
    ]
    positions = [names.index(name) for name in expected_order]
    assert positions == sorted(positions)
    assert "Create GitHub Release" not in names

    rendered = Path(".github/workflows/candidate.yml").read_text(
        encoding="utf-8"
    )
    lowered = rendered.lower()
    assert "cosign sign --yes" in lowered
    assert "--bundle" in lowered
    assert "cosign_private_key" not in lowered
    assert "cosign_password" not in lowered
    assert "always()" in rendered
    assert "INVALID_RUN" in rendered
    assert "candidate.yml@$GITHUB_REF" in rendered
    assert "candidate-${{ github.run_id }}" in rendered

    assert "--download-source" not in rendered
    assert "source-proof" not in rendered
    assert "main-local.yaml" in rendered
    assert "draft-local.yaml" in rendered
    assert "--compare" in rendered
    assert "cache-on-hit.yaml" in rendered
    assert (
        '"supplemental_raw_results": f"{relative}/cache-on-hit-raw.json"'
        in rendered
    )
    assert "verify_server_state.py cache-on" in rendered
    assert "verify_server_state.py cache-off" in rendered

    cache_on_capture = next(
        step for step in steps if step["name"] == "Capture cache-on host state"
    )
    cache_off_capture = next(
        step for step in steps if step["name"] == "Capture cache-off host state"
    )
    assert "cache-on-host-report.json" in str(cache_on_capture["run"])
    assert "cache-off-host-report.json" in str(cache_off_capture["run"])


def test_candidate_binds_local_models_to_committed_test15_manifests() -> None:
    steps = _steps(load_workflow("candidate.yml"))
    record = next(
        step for step in steps if step["name"] == "Record local model manifests"
    )
    run = str(record["run"])
    baseline = (
        "validation/private-reference/"
        "20260714T134918Z-eb706d230c41/model-manifests"
    )

    assert f'--compare "{baseline}/main.yaml"' in run
    assert f'--compare "{baseline}/draft.yaml"' in run


def test_candidate_binds_supply_chain_and_first_machine_evidence() -> None:
    steps = _steps(load_workflow("candidate.yml"))
    scan = next(
        step for step in steps if step["name"] == "Scan image vulnerabilities"
    )
    assert scan["uses"] == (
        "anchore/scan-action@e1165082ffb1fe366ebaf02d8526e7c4989ea9d2"
    )
    assert scan["with"]["sbom"].endswith("/sbom.spdx.json")
    assert scan["with"]["fail-build"] == "true"
    assert scan["with"]["severity-cutoff"] == "high"
    assert scan["with"]["output-format"] == "json"
    assert scan["with"]["output-file"].endswith(
        "/vulnerability-report.json"
    )

    provenance = next(
        step for step in steps if step["name"] == "Attest build provenance"
    )
    assert provenance["id"] == "provenance"
    rendered = Path(".github/workflows/candidate.yml").read_text(
        encoding="utf-8"
    )
    assert "steps.provenance.outputs.bundle-path" in rendered
    assert '"state": "candidate"' in rendered
    assert '"supply_chain"' in rendered
    assert '"legal_review": None' in rendered
    assert '"certification_evidence": [f"{relative}/machine-1.json"]' in rendered
    assert (
        '"license_files": ["LICENSE", "NOTICE", "docs/licenses.md", '
        '"docs/en/licenses.md", "docs/zh-CN/licenses.md"]'
    ) in rendered
    release_rendered = Path(".github/workflows/release.yml").read_text(
        encoding="utf-8"
    )
    for value in (
        "docs/licenses.md",
        "docs/en/licenses.md",
        "docs/zh-CN/licenses.md",
    ):
        assert value in release_rendered
    assert 'root / f"{profile}-host-report.json"' in rendered
    assert '"hardware_fingerprint_sha256": machine_fingerprint' in rendered
    assert '"device_identity_commitment_sha256": device_identity' in rendered
    assert '"independent_physical_machine_attested": True' in rendered
    assert '"issues": []' in rendered
    assert '"$RUN_ROOT/preflight-host-report.json"' in rendered
    for value in (
        "nvidia-container-cli",
        "MemTotal:",
        "MemAvailable:",
        "vbios_version",
        "hw_thermal_slowdown",
        '"power_supply_attested": True',
        '"require_nvidia_container_runtime": True',
        '"device_identity_salt"',
    ):
        assert value in rendered
    assert '"accelerator_pattern": "(?:NVIDIA GB10|DGX Spark)"' in rendered
    assert "nvpmodel" not in rendered
    assert "memory.total" not in rendered
    upload = next(
        step for step in steps if step["name"] == "Upload candidate handoff"
    )
    package = next(
        step for step in steps if step["name"] == "Package candidate handoff"
    )
    assert package["id"] == "package"
    package_run = str(package["run"])
    assert 'tar -czf "$handoff"' in package_run
    assert '"$RUN_ROOT" ".data/candidate/$RELEASE_VERSION"' in package_run
    assert 'echo "handoff=$handoff" >> "$GITHUB_OUTPUT"' in package_run
    assert upload["with"]["path"] == "${{ steps.package.outputs.handoff }}"
    assert ".data/" not in str(upload["with"]["path"])


def test_final_release_verifies_committed_lock_without_rebuilding() -> None:
    workflow = load_workflow("release.yml")
    steps = _steps(workflow)
    names = [step["name"] for step in steps]
    expected_order = [
        "Validate public source",
        "Validate committed final release",
        "Verify committed checksums",
        "Verify image signature and build provenance",
        "Create GitHub Release",
    ]
    positions = [names.index(name) for name in expected_order]
    assert positions == sorted(positions)

    rendered = Path(".github/workflows/release.yml").read_text(encoding="utf-8")
    lowered = rendered.lower()
    for forbidden in (
        "docker/build-push-action",
        "docker build",
        "benchmark/runner/client.py",
        "--download-source",
        "materialize_release.py",
        "self-hosted",
    ):
        assert forbidden not in lowered
    assert 'test -f "releases/$RELEASE_VERSION/release-lock.yaml"' in rendered
    assert 'test "$(cat STABLE_RELEASE)" = "$RELEASE_VERSION"' in rendered
    assert "sha256sum -c" in rendered
    assert "verify_release_files" in rendered
    assert (
        'python tools/verify_final_release.py --lock '
        '"releases/$RELEASE_VERSION/release-lock.yaml" '
        '--repository-root .'
    ) in rendered
    assert "git merge-base --is-ancestor" in rendered
    assert "cosign verify" in rendered
    assert '--bundle "$SIGNATURE_BUNDLE"' in rendered
    assert "gh attestation verify" in rendered
    assert "--bundle" in rendered
    assert "release_state" in rendered
    assert "final" in rendered
    validate_step = next(
        step for step in steps if step["name"] == "Validate committed final release"
    )
    assert "steps.release_meta.outputs" not in str(validate_step["run"])
    release_step = next(
        step for step in steps if step["name"] == "Create GitHub Release"
    )
    assert "releases/${{ env.RELEASE_VERSION }}/evidence/*" in str(
        release_step["with"]
    )


def test_release_successor_whitelist_allows_only_the_final_marketing_switch() -> None:
    rendered = Path(".github/workflows/release.yml").read_text(encoding="utf-8")
    case_block = rendered.split('case "$path" in', 1)[1].split("esac", 1)[0]
    whitelist_arms = re.findall(r"^\s*(.+\))\s*$", case_block, flags=re.MULTILINE)

    assert whitelist_arms == [
        '"releases/$RELEASE_VERSION/"*|reference/*|STABLE_RELEASE|README.md|'
        "README.zh-CN.md|marketing/repository.yaml|assets/social-preview.svg|"
        "assets/social-preview.png|docs/licenses.md|docs/en/licenses.md|"
        "docs/zh-CN/licenses.md|.github/workflows/release.yml|"
        "tools/scan_public_tree.py|tests/test_scan_public_tree.py|"
        "tests/test_workflow_policy.py)",
        "*)",
    ]


def test_every_action_is_pinned_to_an_immutable_commit() -> None:
    for filename in ("ci.yml", "candidate.yml", "release.yml"):
        for step in _steps(load_workflow(filename)):
            if "uses" in step:
                assert ACTION_SHA_RE.fullmatch(str(step["uses"])), step["uses"]


def test_release_validation_step_does_not_read_its_own_outputs() -> None:
    steps = _steps(load_workflow("release.yml"))
    validate = next(
        step for step in steps if step["name"] == "Validate committed final release"
    )
    assert "steps.release_meta.outputs" not in str(validate["run"])


def test_embedded_workflow_python_is_syntax_valid() -> None:
    marker = "python - <<'PY'\n"
    for filename in ("candidate.yml", "release.yml"):
        for step in _steps(load_workflow(filename)):
            run = str(step.get("run", ""))
            if marker not in run:
                continue
            python_source = run.split(marker, 1)[1].rsplit("\nPY", 1)[0]
            compile(python_source, f"{filename}:{step['name']}", "exec")
