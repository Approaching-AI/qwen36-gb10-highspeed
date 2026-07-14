# Qwen3.6-35B-A3B GB10 Private Repository and Test15 Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create `Approaching-AI/qwen36-gb10-highspeed` as a private, clean-history reproduction repository and establish a three-round private reference candidate by rebuilding and running both optimized profiles on Test15.

**Architecture:** Add a private-validation path beside the existing immutable public-release path. It reads a checked-in strict Test15 configuration, hashes already-present host models, builds a fresh local ARM64 image from the audited container context, runs both profiles with actual server-state checks, and emits a candidate-only stability result without falsely comparing the candidate to itself. After local tests pass, publish one audited root tree to a new private GitHub repository, clone it cleanly on Test15, run the full validation, and commit only materialized, sanitized evidence.

**Tech Stack:** Python 3.11+, PyYAML 6.0.3, pytest 9.1.1, Bash, Git, GitHub CLI, Docker Engine/Compose v2, NVIDIA Container Toolkit, SGLang 0.5.12.post1-derived ARM64 runtime, NVIDIA GB10.

---

## Scope and file map

This remains one plan because repository publication, the private validation entry point, and Test15 evidence form one sequential delivery: Test15 cannot validate a clean GitHub clone until the validation code is complete, and the repository cannot claim private reference validation until the Test15 evidence is materialized.

Files created:

```text
private-validation.yaml
validate-private.sh
src/qwen36_repro/private_config.py
src/qwen36_repro/local_image.py
src/qwen36_repro/private_validation.py
tools/materialize_private_validation.py
tests/test_private_config.py
tests/test_local_image.py
tests/test_private_validation.py
tests/test_materialize_private_validation.py
docs/private-validation.md
validation/README.md
```

Files modified:

```text
README.md
pyproject.toml
src/qwen36_repro/metrics.py
tests/test_metrics.py
tests/test_docs_contract.py
tools/scan_public_tree.py
tests/test_scan_public_tree.py
docs/reproduction.md
docs/release-process.md
```

Generated but never committed:

```text
.data/private-runs/
.data/private-evidence/
.venv/
runs/
```

The private validation path must never weaken the formal `reproduce.sh` path. It uses a local OCI image ID and a candidate-only status; the formal path continues to require a signed GHCR digest, release lock, dual-source proof, and second-machine certification.

### Task 1: Lock the private validation configuration and repository naming

**Files:**
- Create: `private-validation.yaml`
- Create: `src/qwen36_repro/private_config.py`
- Create: `tests/test_private_config.py`

- [ ] **Step 1: Write failing configuration and naming tests**

```python
# tests/test_private_config.py
from pathlib import Path

import pytest
import yaml

from qwen36_repro.private_config import (
    PrivateConfigError,
    load_private_config,
)


def test_checked_in_private_config_is_exact_and_strict() -> None:
    config = load_private_config(Path("private-validation.yaml"))
    assert config.repository == "Approaching-AI/qwen36-gb10-highspeed"
    assert config.base_image.startswith("docker.io/lmsysorg/sglang@sha256:")
    assert config.sglang_commit == "5a15cde858ea09b77116212a39356f2fc51b8584"
    assert config.main_directory == "Qwen3.6-35B-A3B"
    assert config.draft_directory == "Qwen3.6-35B-A3B-DFlash"
    hardware = config.hardware_spec("a" * 64)
    assert hardware.driver_pattern == r"580\.126\.09"
    assert hardware.kernel_pattern == r"6\.14\.0\-1015\-nvidia"
    assert hardware.cuda_version_pattern == r"13\.0"
    assert hardware.firmware_pattern == r"9A\.0B\.0F\.00\.1D"


def test_private_config_rejects_mutable_image_and_unknown_keys(
    tmp_path: Path,
) -> None:
    raw = yaml.safe_load(Path("private-validation.yaml").read_text())
    raw["runtime"]["base_image"] = "docker.io/lmsysorg/sglang:latest"
    raw["unexpected"] = True
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(PrivateConfigError):
        load_private_config(path)
```

- [ ] **Step 2: Run the tests and verify they fail**

Run:

```bash
.venv/bin/pytest tests/test_private_config.py -v
```

Expected: collection fails because `qwen36_repro.private_config` and `private-validation.yaml` do not exist.

- [ ] **Step 3: Add the exact checked-in configuration**

```yaml
# private-validation.yaml
schema_version: 1
repository: Approaching-AI/qwen36-gb10-highspeed
runtime:
  base_image: docker.io/lmsysorg/sglang@sha256:f9860e7a07845585ccf082ec97bba712086bf10ef9ddaa317085a4a0316a4b8e
  sglang_commit: 5a15cde858ea09b77116212a39356f2fc51b8584
  release_version: private-reference-v1
hardware:
  os: linux
  architecture: arm64
  accelerator_pattern: '(?:NVIDIA GB10|DGX Spark)'
  driver: 580.126.09
  kernel: 6.14.0-1015-nvidia
  cuda: '13.0'
  firmware: 9A.0B.0F.00.1D
  minimum_free_bytes: 160000000000
  minimum_memory_mib: 120000
  minimum_available_memory_bytes: 80000000000
  maximum_temperature_c: 80
  power_supply_requirement: NVIDIA supplied 240W adapter
models:
  main:
    directory: Qwen3.6-35B-A3B
  draft:
    directory: Qwen3.6-35B-A3B-DFlash
profiles:
  - cache-on
  - cache-off
```

- [ ] **Step 4: Implement strict configuration parsing**

```python
# src/qwen36_repro/private_config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import yaml

from .lockfile import (
    GB10_ACCELERATOR_PATTERN,
    HardwareSpec,
    STRICT_CUDA_VERSION,
    STRICT_MAXIMUM_TEMPERATURE_C,
    STRICT_MINIMUM_AVAILABLE_MEMORY_BYTES,
    STRICT_MINIMUM_FREE_BYTES,
    STRICT_MINIMUM_MEMORY_MIB,
    STRICT_POWER_SUPPLY_REQUIREMENT,
    validate_strict_hardware_spec,
)


SHA256_IMAGE_RE = re.compile(r"^[a-z0-9./_-]+@sha256:[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class PrivateConfigError(ValueError):
    pass


@dataclass(frozen=True)
class PrivateValidationConfig:
    repository: str
    base_image: str
    sglang_commit: str
    release_version: str
    hardware_values: dict[str, object]
    main_directory: str
    draft_directory: str
    profiles: tuple[str, ...]

    def hardware_spec(self, salt: str) -> HardwareSpec:
        values = self.hardware_values
        spec = HardwareSpec(
            os=str(values["os"]),
            architecture=str(values["architecture"]),
            accelerator_pattern=str(values["accelerator_pattern"]),
            driver_pattern=re.escape(str(values["driver"])),
            kernel_pattern=re.escape(str(values["kernel"])),
            minimum_free_bytes=int(values["minimum_free_bytes"]),
            cuda_version_pattern=re.escape(str(values["cuda"])),
            firmware_pattern=re.escape(str(values["firmware"])),
            minimum_memory_mib=int(values["minimum_memory_mib"]),
            minimum_available_memory_bytes=int(
                values["minimum_available_memory_bytes"]
            ),
            maximum_temperature_c=int(values["maximum_temperature_c"]),
            require_nvidia_container_runtime=True,
            power_supply_requirement=str(values["power_supply_requirement"]),
            device_identity_salt=salt,
        )
        validate_strict_hardware_spec(spec)
        return spec


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise PrivateConfigError(f"{label} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _exact_keys(value: dict[str, object], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise PrivateConfigError(f"{label} keys must equal {sorted(expected)}")


def load_private_config(path: Path) -> PrivateValidationConfig:
    try:
        raw = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "root")
    except (OSError, yaml.YAMLError) as error:
        raise PrivateConfigError(f"unable to read private config: {path}") from error
    _exact_keys(
        raw,
        {"schema_version", "repository", "runtime", "hardware", "models", "profiles"},
        "root",
    )
    if raw["schema_version"] != 1:
        raise PrivateConfigError("schema_version must equal one")
    runtime = _mapping(raw["runtime"], "runtime")
    _exact_keys(runtime, {"base_image", "sglang_commit", "release_version"}, "runtime")
    base_image = str(runtime["base_image"])
    commit = str(runtime["sglang_commit"])
    if not SHA256_IMAGE_RE.fullmatch(base_image) or not COMMIT_RE.fullmatch(commit):
        raise PrivateConfigError("runtime must use immutable image and commit values")
    hardware = _mapping(raw["hardware"], "hardware")
    _exact_keys(
        hardware,
        {
            "os", "architecture", "accelerator_pattern", "driver", "kernel",
            "cuda", "firmware", "minimum_free_bytes", "minimum_memory_mib",
            "minimum_available_memory_bytes", "maximum_temperature_c",
            "power_supply_requirement",
        },
        "hardware",
    )
    models = _mapping(raw["models"], "models")
    _exact_keys(models, {"main", "draft"}, "models")
    main = _mapping(models["main"], "models.main")
    draft = _mapping(models["draft"], "models.draft")
    _exact_keys(main, {"directory"}, "models.main")
    _exact_keys(draft, {"directory"}, "models.draft")
    profiles = tuple(str(item) for item in raw["profiles"]) if isinstance(raw["profiles"], list) else ()
    if profiles != ("cache-on", "cache-off"):
        raise PrivateConfigError("profiles must be cache-on followed by cache-off")
    config = PrivateValidationConfig(
        repository=str(raw["repository"]),
        base_image=base_image,
        sglang_commit=commit,
        release_version=str(runtime["release_version"]),
        hardware_values=hardware,
        main_directory=str(main["directory"]),
        draft_directory=str(draft["directory"]),
        profiles=profiles,
    )
    if config.repository != "Approaching-AI/qwen36-gb10-highspeed":
        raise PrivateConfigError("unexpected repository identity")
    spec = config.hardware_spec("a" * 64)
    if (
        spec.accelerator_pattern != GB10_ACCELERATOR_PATTERN
        or spec.cuda_version_pattern != re.escape(STRICT_CUDA_VERSION)
        or spec.minimum_free_bytes != STRICT_MINIMUM_FREE_BYTES
        or spec.minimum_memory_mib != STRICT_MINIMUM_MEMORY_MIB
        or spec.minimum_available_memory_bytes != STRICT_MINIMUM_AVAILABLE_MEMORY_BYTES
        or spec.maximum_temperature_c != STRICT_MAXIMUM_TEMPERATURE_C
        or spec.power_supply_requirement != STRICT_POWER_SUPPLY_REQUIREMENT
    ):
        raise PrivateConfigError("private hardware thresholds are not strict")
    return config
```

- [ ] **Step 5: Run focused tests**

Run:

```bash
.venv/bin/pytest tests/test_private_config.py -v
```

Expected: `2 passed`.

- [ ] **Step 6: Commit the configuration contract**

```bash
git add private-validation.yaml src/qwen36_repro/private_config.py tests/test_private_config.py
git commit -m "feat: lock private GB10 validation inputs"
```

### Task 2: Add a non-self-referential candidate stability evaluator

**Files:**
- Modify: `src/qwen36_repro/metrics.py`
- Modify: `tests/test_metrics.py`

- [ ] **Step 1: Write failing candidate-summary tests**

```python
# append to tests/test_metrics.py
from qwen36_repro.metrics import summarize_candidate


def test_candidate_summary_uses_three_rounds_without_reference() -> None:
    rows = [
        {
            "round": round_number,
            "ttft_ms": value,
            "prefill_tps": 10000.0 / value,
            "decode_tps": 70.0,
        }
        for round_number, value in ((1, 100.0), (2, 101.0), (3, 99.0))
    ]
    result = summarize_candidate(rows, cv_limit=0.03)
    assert result.status == "PRIVATE_REFERENCE_VALIDATED"
    assert result.medians["ttft_ms"] == 100.0
    assert "ratios" not in result.to_dict()


def test_candidate_summary_rejects_unstable_rounds() -> None:
    rows = [
        {
            "round": round_number,
            "ttft_ms": value,
            "prefill_tps": 100.0,
            "decode_tps": 70.0,
        }
        for round_number, value in ((1, 100.0), (2, 130.0), (3, 70.0))
    ]
    assert summarize_candidate(rows, cv_limit=0.03).status == "INVALID_RUN"
```

- [ ] **Step 2: Run the tests and verify they fail**

Run:

```bash
.venv/bin/pytest tests/test_metrics.py -v
```

Expected: import fails because `summarize_candidate` does not exist.

- [ ] **Step 3: Refactor round aggregation and implement candidate status**

Add to `src/qwen36_repro/metrics.py`:

```python
@dataclass(frozen=True)
class CandidateEvaluation:
    status: str
    medians: dict[str, float]
    cv: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _round_summary(
    rows: list[dict[str, float]],
) -> tuple[dict[str, float], dict[str, float]]:
    metric_names = ("ttft_ms", "prefill_tps", "decode_tps")
    by_round: dict[str, list[float]] = {}
    for metric in metric_names:
        round_values: list[float] = []
        for round_number in (1, 2, 3):
            samples = [
                float(row[metric])
                for row in rows
                if int(row["round"]) == round_number
            ]
            if not samples or not all(
                math.isfinite(value) and value >= 0 for value in samples
            ):
                raise ValueError(
                    f"round {round_number} has invalid {metric} samples"
                )
            round_values.append(float(median(samples)))
        by_round[metric] = round_values
    medians = {
        metric: float(median(values))
        for metric, values in by_round.items()
    }
    cv = {
        metric: (
            pstdev(values) / fmean(values)
            if fmean(values)
            else float("inf")
        )
        for metric, values in by_round.items()
    }
    return medians, cv


def summarize_candidate(
    rows: list[dict[str, float]],
    cv_limit: float,
) -> CandidateEvaluation:
    if cv_limit <= 0:
        raise ValueError("cv_limit must be positive")
    medians, cv = _round_summary(rows)
    status = (
        "INVALID_RUN"
        if any(value > cv_limit for value in cv.values())
        else "PRIVATE_REFERENCE_VALIDATED"
    )
    return CandidateEvaluation(status, medians, cv)
```

Replace the duplicate aggregation at the start of `evaluate()` with:

```python
    medians, cv = _round_summary(rows)
```

Keep the existing ratio and public-release status logic unchanged.

- [ ] **Step 4: Run focused and regression tests**

Run:

```bash
.venv/bin/pytest tests/test_metrics.py tests/test_cli.py tests/test_materialize_release.py -q
```

Expected: all selected tests pass and the existing public evaluator retains its status semantics.

- [ ] **Step 5: Commit the candidate evaluator**

```bash
git add src/qwen36_repro/metrics.py tests/test_metrics.py
git commit -m "feat: summarize private reference candidates"
```

### Task 3: Build and verify a fresh local runtime image

**Files:**
- Create: `src/qwen36_repro/local_image.py`
- Create: `tests/test_local_image.py`

- [ ] **Step 1: Write failing image-build contract tests**

```python
# tests/test_local_image.py
from pathlib import Path

import pytest

from qwen36_repro.local_image import build_local_image
from qwen36_repro.private_config import load_private_config


def test_local_image_is_built_without_cache_and_verified(tmp_path: Path) -> None:
    config = load_private_config(Path("private-validation.yaml"))
    commands: list[list[str]] = []
    context = tmp_path / "container"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")

    def run(command: list[str]) -> None:
        commands.append(command)

    def capture(command: list[str]) -> str:
        commands.append(command)
        if command[1:3] == ["image", "inspect"] and "{{.Id}}" in command:
            return "sha256:" + "b" * 64 + "\n"
        return (
            '{"org.opencontainers.image.revision":"' + "a" * 40 + '",'
            '"org.opencontainers.image.source":"https://github.com/'
            'Approaching-AI/qwen36-gb10-highspeed",'
            '"io.qwen36.base.image":"' + config.base_image + '",'
            '"io.qwen36.sglang.commit":"' + config.sglang_commit + '"}\n'
        )

    result = build_local_image(
        tmp_path,
        config,
        "a" * 40,
        run=run,
        capture=capture,
    )
    build = commands[0]
    assert build[:3] == ["docker", "build", "--pull"]
    assert "--no-cache" in build
    assert result.image_id == "sha256:" + "b" * 64
    assert any("/opt/qwen36/verify_image.py" in item for item in commands[-1])


def test_local_image_rejects_wrong_revision_label(tmp_path: Path) -> None:
    config = load_private_config(Path("private-validation.yaml"))
    context = tmp_path / "container"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")

    def capture(command: list[str]) -> str:
        if "{{.Id}}" in command:
            return "sha256:" + "b" * 64 + "\n"
        return "{}\n"

    with pytest.raises(RuntimeError, match="label mismatch"):
        build_local_image(
            tmp_path,
            config,
            "a" * 40,
            run=lambda _command: None,
            capture=capture,
        )
```

- [ ] **Step 2: Run the tests and verify they fail**

Run:

```bash
.venv/bin/pytest tests/test_local_image.py -v
```

Expected: import fails because `qwen36_repro.local_image` does not exist.

- [ ] **Step 3: Implement immutable local image build and inspection**

```python
# src/qwen36_repro/local_image.py
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess

from .private_config import PrivateValidationConfig


Run = Callable[[list[str]], None]
Capture = Callable[[list[str]], str]
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


@dataclass(frozen=True)
class LocalImage:
    ref: str
    image_id: str
    labels: dict[str, str]


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def _capture(command: list[str]) -> str:
    return subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=True,
    ).stdout


def build_local_image(
    root: Path,
    config: PrivateValidationConfig,
    commit: str,
    *,
    run: Run = _run,
    capture: Capture = _capture,
) -> LocalImage:
    if not COMMIT_RE.fullmatch(commit):
        raise ValueError("commit must contain 40 lowercase hex characters")
    root = root.resolve(strict=True)
    context = root / "container"
    if not (context / "Dockerfile").is_file():
        raise FileNotFoundError(context / "Dockerfile")
    ref = f"qwen36-gb10-highspeed:private-{commit[:12]}"
    source = f"https://github.com/{config.repository}"
    run(
        [
            "docker", "build", "--pull", "--no-cache",
            "--file", str(context / "Dockerfile"),
            "--tag", ref,
            "--build-arg", f"BASE_IMAGE={config.base_image}",
            "--build-arg", f"SOURCE_REPOSITORY={source}",
            "--build-arg", f"SOURCE_COMMIT={commit}",
            "--build-arg", f"SGLANG_COMMIT={config.sglang_commit}",
            "--build-arg", f"RELEASE_VERSION={config.release_version}",
            str(context),
        ]
    )
    image_id = capture(
        ["docker", "image", "inspect", ref, "--format", "{{.Id}}"]
    ).strip()
    labels_raw = capture(
        [
            "docker", "image", "inspect", ref,
            "--format", "{{json .Config.Labels}}",
        ]
    )
    labels_value = json.loads(labels_raw)
    labels = {str(key): str(value) for key, value in labels_value.items()}
    expected = {
        "org.opencontainers.image.source": source,
        "org.opencontainers.image.revision": commit,
        "io.qwen36.base.image": config.base_image,
        "io.qwen36.sglang.commit": config.sglang_commit,
    }
    if not IMAGE_ID_RE.fullmatch(image_id):
        raise RuntimeError(f"invalid local image ID: {image_id}")
    mismatches = [
        key for key, value in expected.items() if labels.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(f"image label mismatch: {mismatches}")
    run(
        [
            "docker", "run", "--rm", "--entrypoint", "python3", ref,
            "/opt/qwen36/verify_image.py", "postinstall",
        ]
    )
    return LocalImage(ref, image_id, labels)
```

- [ ] **Step 4: Run focused tests**

Run:

```bash
.venv/bin/pytest tests/test_local_image.py tests/test_container_contract.py tests/test_verify_image.py -q
```

Expected: all selected tests pass.

- [ ] **Step 5: Commit the local image builder**

```bash
git add src/qwen36_repro/local_image.py tests/test_local_image.py
git commit -m "feat: build audited private validation image"
```

### Task 4: Orchestrate private model hashing, preflight, profiles, and cleanup

**Files:**
- Create: `src/qwen36_repro/private_validation.py`
- Create: `tests/test_private_validation.py`
- Create: `validate-private.sh`
- Modify: `pyproject.toml`

- [ ] **Step 1: Write failing parser and orchestration-order tests**

```python
# tests/test_private_validation.py
from pathlib import Path
from types import SimpleNamespace

import pytest

import qwen36_repro.private_validation as private


def test_parser_requires_model_root_and_supports_all_profiles() -> None:
    args = private.build_parser().parse_args(
        ["--model-root", "/models", "--profiles", "all"]
    )
    assert args.model_root == Path("/models")
    assert args.profiles == "all"


def test_private_validation_runs_both_profiles_and_cleans_each(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[str] = []
    root = tmp_path / "repo"
    root.mkdir()
    (root / "private-validation.yaml").write_text(
        Path("private-validation.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    model_root = tmp_path / "models"
    for name in ("Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B-DFlash"):
        (model_root / name).mkdir(parents=True)

    monkeypatch.setattr(private, "repository_state", lambda _root: ("a" * 40, "main"))
    monkeypatch.setattr(
        private,
        "probe_host",
        lambda *_args, **_kwargs: SimpleNamespace(strict_ok=True, issues=()),
    )
    monkeypatch.setattr(
        private,
        "generate_model_manifests",
        lambda *_args, **_kwargs: calls.append("manifests") or {"main": "1", "draft": "2"},
    )
    monkeypatch.setattr(private, "build_local_image", lambda *_args, **_kwargs: SimpleNamespace(ref="image", image_id="sha256:" + "b" * 64, labels={}))
    monkeypatch.setattr(private, "start", lambda *_args, **_kwargs: calls.append("start"))
    monkeypatch.setattr(private, "verify_server", lambda profile, *_args, **_kwargs: calls.append(f"verify {profile}") or {})
    monkeypatch.setattr(
        private,
        "run_workload",
        lambda profile, supplemental, *_args, **_kwargs: calls.append(
            f"benchmark {profile}{'-hit' if supplemental else ''}"
        ) or [
            {"round": round_number, "ttft_ms": 100.0, "prefill_tps": 200.0, "decode_tps": 70.0}
            for round_number in (1, 2, 3)
        ],
    )
    monkeypatch.setattr(private, "stop", lambda *_args, **_kwargs: calls.append("stop"))

    args = private.build_parser().parse_args(
        [
            "--model-root", str(model_root),
            "--runs-root", str(tmp_path / "runs"),
            "--profiles", "all",
        ]
    )
    assert private.run_private_validation(args, root=root) == 0
    assert calls == [
        "manifests", "manifests",
        "start", "verify cache-on", "benchmark cache-on",
        "benchmark cache-on-hit", "stop",
        "start", "verify cache-off", "benchmark cache-off", "stop",
    ]
```

- [ ] **Step 2: Add failure-path tests before implementation**

```python
def test_private_validation_stops_after_benchmark_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[str] = []
    main = tmp_path / "main"
    draft = tmp_path / "draft"
    main.mkdir()
    draft.mkdir()
    monkeypatch.setattr(private, "runtime_environment", lambda *_args: {})
    monkeypatch.setattr(private, "start", lambda *_args, **_kwargs: calls.append("start"))
    monkeypatch.setattr(private, "verify_server", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(private, "run_workload", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("benchmark failed")))
    monkeypatch.setattr(private, "stop", lambda *_args, **_kwargs: calls.append("stop"))
    with pytest.raises(RuntimeError, match="benchmark failed"):
        private._run_profile(
            "cache-on",
            "local-image",
            tmp_path,
            "main",
            "draft",
            tmp_path / "run",
            {"strict_ok": True, "issues": []},
            root=Path.cwd(),
        )
    assert calls == ["start", "stop"]


def test_private_validation_rejects_changed_second_manifest() -> None:
    with pytest.raises(RuntimeError, match="model manifest changed"):
        private.assert_manifest_set_equal(
            {"main": "a", "draft": "b"},
            {"main": "a", "draft": "c"},
        )
```

- [ ] **Step 3: Run tests and verify they fail**

Run:

```bash
.venv/bin/pytest tests/test_private_validation.py -v
```

Expected: import fails because `qwen36_repro.private_validation` does not exist.

- [ ] **Step 4: Implement the private-validation module**

Create `src/qwen36_repro/private_validation.py` with these concrete interfaces:

```python
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import secrets
import subprocess
import sys
from typing import Any

import yaml

from .host import probe_host
from .local_image import build_local_image
from .metrics import summarize_candidate
from .private_config import load_private_config
from .report import redact_tree, write_json
from .runtime import runtime_environment, start, stop
from .server_state import verify_server
from .cli import run_locked_workload


REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATHS = {
    "cache-on": (
        "profiles/cache-on/compose.yaml",
        "benchmark/workloads/cache-on.yaml",
        "benchmark/workloads/cache-on-hit.yaml",
    ),
    "cache-off": (
        "profiles/cache-off/compose.yaml",
        "benchmark/workloads/cache-off.yaml",
        None,
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="validate-private.sh")
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path(".data/private-runs"))
    parser.add_argument(
        "--profiles",
        choices=("all", "cache-on", "cache-off"),
        default="all",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("private-validation.yaml"),
    )
    return parser


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repository_state(root: Path) -> tuple[str, str]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True,
        text=True, capture_output=True,
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "branch", "--show-current"], cwd=root, check=True,
        text=True, capture_output=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, check=True,
        text=True, capture_output=True,
    ).stdout.strip()
    if dirty:
        raise RuntimeError("private validation requires a clean worktree")
    if branch != "main":
        raise RuntimeError(f"private validation requires main, found {branch!r}")
    origin = subprocess.run(
        ["git", "remote", "get-url", "origin"], cwd=root, check=True,
        text=True, capture_output=True,
    ).stdout.strip()
    allowed = {
        "git@github.com:Approaching-AI/qwen36-gb10-highspeed.git",
        "https://github.com/Approaching-AI/qwen36-gb10-highspeed.git",
    }
    if origin not in allowed:
        raise RuntimeError(f"unexpected origin repository: {origin!r}")
    return commit, branch


def generate_model_manifests(
    root: Path,
    model_root: Path,
    output: Path,
    main_directory: str,
    draft_directory: str,
) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    for model, directory in (("main", main_directory), ("draft", draft_directory)):
        destination = output / f"{model}.yaml"
        subprocess.run(
            [
                sys.executable,
                str(root / "tools/make_model_manifest.py"),
                str(model_root / directory),
                "--model", model,
                "--directory", directory,
                "--output", str(destination),
            ],
            cwd=root,
            check=True,
        )
        result[model] = file_sha256(destination)
    return result


def assert_manifest_set_equal(
    before: dict[str, str],
    after: dict[str, str],
) -> None:
    if before != after:
        raise RuntimeError(
            f"model manifest changed: before={before}, after={after}"
        )


def _public(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return redact_tree(asdict(value))
    if hasattr(value, "__dict__"):
        return redact_tree(vars(value))
    return redact_tree(value)
```

Complete the module with `run_workload`, `_run_profile`, and `run_private_validation` using the following exact behavior:

```python
def run_workload(
    profile: str,
    supplemental: bool,
    run_dir: Path,
    *,
    root: Path = REPO_ROOT,
) -> list[dict[str, float]]:
    _compose, core, extra = PROFILE_PATHS[profile]
    relative = extra if supplemental else core
    if relative is None:
        raise ValueError(f"{profile} has no supplemental workload")
    workload = root / relative
    output = run_dir / ("cache-hit-raw.json" if supplemental else "raw-results.json")
    return run_locked_workload(
        workload,
        output,
        file_sha256(workload),
        root=root,
    )


def _run_profile(
    profile: str,
    image_ref: str,
    model_root: Path,
    main_directory: str,
    draft_directory: str,
    run_dir: Path,
    host_report: object,
    *,
    root: Path = REPO_ROOT,
) -> dict[str, object]:
    compose_relative, _core, supplemental = PROFILE_PATHS[profile]
    compose = root / compose_relative
    env = runtime_environment(
        image_ref,
        model_root / main_directory,
        model_root / draft_directory,
        run_dir,
    )
    project = f"qwen36-private-{profile}-{run_dir.parent.name[-12:]}"
    started = False
    try:
        started = True
        start(compose, project, env, "http://127.0.0.1:30000/health")
        server_state = verify_server(profile, "http://127.0.0.1:30000/health")
        rows = run_workload(profile, False, run_dir, root=root)
        evaluation = summarize_candidate(rows, cv_limit=0.03)
        supplemental_rows = (
            run_workload(profile, True, run_dir, root=root)
            if supplemental is not None
            else None
        )
        supplemental_evaluation = (
            summarize_candidate(supplemental_rows, cv_limit=0.03).to_dict()
            if supplemental_rows is not None
            else None
        )
        write_json(run_dir / "environment.json", _public(host_report))
        write_json(run_dir / "server-state.json", server_state)
        write_json(
            run_dir / "summary.json",
            {
                "profile": profile,
                "status": evaluation.status,
                "evaluation": evaluation.to_dict(),
                "supplemental_evaluation": supplemental_evaluation,
                "supplemental_result_file": (
                    "cache-hit-raw.json" if supplemental_rows is not None else None
                ),
            },
        )
        return {
            "profile": profile,
            "status": evaluation.status,
            "evaluation": evaluation.to_dict(),
        }
    finally:
        if started:
            stop(compose, project, env)


def run_private_validation(
    args: argparse.Namespace,
    *,
    root: Path = REPO_ROOT,
) -> int:
    root = root.resolve(strict=True)
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = load_private_config(config_path)
    commit, branch = repository_state(root)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + commit[:12]
    runs_root = args.runs_root if args.runs_root.is_absolute() else root / args.runs_root
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    salt = secrets.token_hex(32)
    hardware = config.hardware_spec(salt)
    initial_host = probe_host(hardware, args.model_root)
    write_json(run_dir / "preflight.json", _public(initial_host))
    if not initial_host.strict_ok:
        write_json(
            run_dir / "candidate.json",
            {"status": "COMPATIBILITY_RUN", "issues": list(initial_host.issues)},
        )
        return 1
    before = generate_model_manifests(
        root, args.model_root, run_dir / "model-manifests-before",
        config.main_directory, config.draft_directory,
    )
    image = build_local_image(root, config, commit)
    after = generate_model_manifests(
        root, args.model_root, run_dir / "model-manifests",
        config.main_directory, config.draft_directory,
    )
    assert_manifest_set_equal(before, after)
    selected = config.profiles if args.profiles == "all" else (args.profiles,)
    profile_results: list[dict[str, object]] = []
    for profile in selected:
        host = probe_host(hardware, args.model_root)
        if not host.strict_ok:
            raise RuntimeError(
                f"strict host check failed before {profile}: {host.issues}"
            )
        profile_results.append(
            _run_profile(
                profile, image.ref, args.model_root,
                config.main_directory, config.draft_directory,
                run_dir / profile, host, root=root,
            )
        )
        after_stop = probe_host(hardware, args.model_root)
        if not after_stop.strict_ok:
            raise RuntimeError(
                f"strict host check failed after {profile}: {after_stop.issues}"
            )
    status = (
        "PRIVATE_REFERENCE_VALIDATED"
        if len(profile_results) == 2
        and all(item["status"] == "PRIVATE_REFERENCE_VALIDATED" for item in profile_results)
        else "INVALID_RUN"
    )
    candidate = {
        "schema_version": 1,
        "candidate_id": run_id,
        "status": status,
        "repository": config.repository,
        "git_commit": commit,
        "git_branch": branch,
        "image": {"ref": image.ref, "image_id": image.image_id, "labels": image.labels},
        "hardware": {"device_identity_salt": salt},
        "model_manifest_sha256": after,
        "profiles": profile_results,
        "public_release": False,
    }
    write_json(run_dir / "candidate.json", candidate)
    (runs_root / "LATEST").write_text(str(run_dir.resolve()) + "\n", encoding="utf-8")
    print(run_dir)
    return 0 if status == "PRIVATE_REFERENCE_VALIDATED" else 2


def main() -> int:
    try:
        return run_private_validation(build_parser().parse_args())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"private validation failed: {redact_tree(str(error))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
```

For `run_profile_for_test`, add a narrow test adapter that accepts injected `compose`, `env`, and callables and contains the same `try/finally` cleanup shape; do not invoke it from production. This adapter exists only to prove cleanup when the workload raises.

- [ ] **Step 5: Add the shell entry point**

```bash
#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$root/.venv/bin/python" ]]; then
  python3 -m venv "$root/.venv"
  "$root/.venv/bin/pip" install "$root"
fi
cd "$root"
exec "$root/.venv/bin/python" -m qwen36_repro.private_validation "$@"
```

Save as `validate-private.sh`, mark it executable, and add this script entry to `pyproject.toml`:

```toml
qwen36-private-validate = "qwen36_repro.private_validation:main"
```

- [ ] **Step 6: Run orchestration tests**

Run:

```bash
chmod +x validate-private.sh
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest tests/test_private_validation.py tests/test_runtime.py tests/test_server_state.py -q
```

Expected: all selected tests pass; the order test proves both profiles run sequentially and each calls `stop`.

- [ ] **Step 7: Commit the private validator**

```bash
git add validate-private.sh pyproject.toml src/qwen36_repro/private_validation.py tests/test_private_validation.py
git commit -m "feat: orchestrate private GB10 validation"
```

### Task 5: Materialize only sanitized, recomputable candidate evidence

**Files:**
- Create: `tools/materialize_private_validation.py`
- Create: `tests/test_materialize_private_validation.py`
- Create: `validation/README.md`
- Modify: `tools/scan_public_tree.py`
- Modify: `tests/test_scan_public_tree.py`

- [ ] **Step 1: Write failing materialization tests**

```python
# tests/test_materialize_private_validation.py
from pathlib import Path
import json

import pytest

from tools.materialize_private_validation import (
    MaterializationError,
    materialize,
)


def write_valid_run(root: Path) -> None:
    (root / "model-manifests").mkdir(parents=True)
    for name in ("main", "draft"):
        (root / "model-manifests" / f"{name}.yaml").write_text(
            f"schema_version: 1\nmodel: {name}\ndirectory: Model\nfiles:\n"
            "  - path: config.json\n    size: 2\n    sha256: " + "a" * 64 + "\n",
            encoding="utf-8",
        )
    profiles = []
    for name in ("cache-on", "cache-off"):
        directory = root / name
        directory.mkdir()
        rows = [
            {"round": round_number, "ttft_ms": 100.0, "prefill_tps": 200.0, "decode_tps": 70.0}
            for round_number in (1, 2, 3)
        ]
        (directory / "raw-results.json").write_text(json.dumps(rows), encoding="utf-8")
        (directory / "summary.json").write_text(
            json.dumps({"profile": name, "status": "PRIVATE_REFERENCE_VALIDATED"}),
            encoding="utf-8",
        )
        (directory / "environment.json").write_text(
            json.dumps({"strict_ok": True, "issues": []}), encoding="utf-8"
        )
        (directory / "server-state.json").write_text("{}", encoding="utf-8")
        if name == "cache-on":
            (directory / "cache-hit-raw.json").write_text(
                json.dumps(rows), encoding="utf-8"
            )
        profiles.append({"profile": name, "status": "PRIVATE_REFERENCE_VALIDATED"})
    (root / "candidate.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "candidate_id": "20260714T120000Z-" + "b" * 12,
                "status": "PRIVATE_REFERENCE_VALIDATED",
                "repository": "Approaching-AI/qwen36-gb10-highspeed",
                "git_commit": "b" * 40,
                "image": {"image_id": "sha256:" + "c" * 64},
                "hardware": {"device_identity_salt": "d" * 64},
                "profiles": profiles,
                "public_release": False,
            }
        ),
        encoding="utf-8",
    )


def test_materialize_copies_only_allowlisted_evidence(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    write_valid_run(run)
    (run / "server.log").write_text("must stay local", encoding="utf-8")
    output = tmp_path / "public"
    materialize(run, output)
    assert (output / "candidate.json").is_file()
    assert not (output / "server.log").exists()
    assert (output / "checksums.txt").is_file()


def test_materialize_rejects_non_strict_candidate(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    write_valid_run(run)
    candidate = json.loads((run / "candidate.json").read_text())
    candidate["status"] = "INVALID_RUN"
    (run / "candidate.json").write_text(json.dumps(candidate), encoding="utf-8")
    with pytest.raises(MaterializationError, match="not validated"):
        materialize(run, tmp_path / "public")
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
.venv/bin/pytest tests/test_materialize_private_validation.py -v
```

Expected: import fails because the materializer does not exist.

- [ ] **Step 3: Implement allowlist materialization and checksums**

`tools/materialize_private_validation.py` must:

1. Require top-level status `PRIVATE_REFERENCE_VALIDATED`, repository identity `Approaching-AI/qwen36-gb10-highspeed`, `public_release: false`, a 40-hex commit, and a `sha256:` OCI image ID.
2. Require exactly `cache-on` and `cache-off`; each profile must have status `PRIVATE_REFERENCE_VALIDATED`, `environment.json` with `strict_ok: true` and empty `issues`, exactly three rounds in `raw-results.json`, and a parseable `summary.json`.
3. Re-run `summarize_candidate(rows, 0.03)` and require the result to remain `PRIVATE_REFERENCE_VALIDATED`.
4. Copy only this allowlist:

```python
ALLOWLIST = (
    "candidate.json",
    "model-manifests/main.yaml",
    "model-manifests/draft.yaml",
    "cache-on/environment.json",
    "cache-on/server-state.json",
    "cache-on/raw-results.json",
    "cache-on/cache-hit-raw.json",
    "cache-on/summary.json",
    "cache-off/environment.json",
    "cache-off/server-state.json",
    "cache-off/raw-results.json",
    "cache-off/summary.json",
)
```

5. Read each source as UTF-8, call `redact()` on text before writing, reject any source or destination symlink, and use `resolve().relative_to(run_root)` to prevent path escape.
6. Write `checksums.txt` with sorted `SHA256  relative/path` entries for every copied file.
7. Write `report.md` containing candidate ID, non-public status, image ID, and the three medians/CVs for both profiles.
8. Refuse an existing output directory so a retry cannot overwrite evidence.
9. Run `tools/scan_public_tree.py --root "$OUTPUT"` and fail if it returns nonzero.

Implement the interfaces and CLI with this structure:

```python
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

import yaml

from qwen36_repro.metrics import summarize_candidate
from qwen36_repro.report import redact, write_json


COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
CANDIDATE_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}$")


class MaterializationError(ValueError):
    pass


def _safe_file(root: Path, relative: str) -> Path:
    parsed = PurePosixPath(relative)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise MaterializationError(f"unsafe evidence path: {relative}")
    path = root.joinpath(*parsed.parts)
    if path.is_symlink():
        raise MaterializationError(f"evidence source is a symlink: {relative}")
    try:
        path.resolve(strict=True).relative_to(root)
    except (FileNotFoundError, ValueError) as error:
        raise MaterializationError(f"evidence source is missing or unsafe: {relative}") from error
    if not path.is_file():
        raise MaterializationError(f"evidence source is not a file: {relative}")
    return path


def _read_json(path: Path, label: str) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise MaterializationError(f"unable to read {label}") from error


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path, profile: str) -> list[dict[str, float]]:
    value = _read_json(path, f"{profile} raw results")
    if not isinstance(value, list) or not value:
        raise MaterializationError(f"{profile} raw results must be a non-empty list")
    rows = [dict(item) for item in value if isinstance(item, dict)]
    if len(rows) != len(value) or {int(item["round"]) for item in rows} != {1, 2, 3}:
        raise MaterializationError(f"{profile} requires exactly rounds 1, 2, and 3")
    return rows


def materialize(run_root: Path, output: Path) -> None:
    run_root = run_root.resolve(strict=True)
    if output.exists():
        raise MaterializationError(f"output already exists: {output}")
    candidate_path = _safe_file(run_root, "candidate.json")
    candidate = _read_json(candidate_path, "candidate")
    if not isinstance(candidate, dict):
        raise MaterializationError("candidate must be a JSON object")
    image = candidate.get("image")
    hardware = candidate.get("hardware")
    profiles = candidate.get("profiles")
    if (
        candidate.get("schema_version") != 1
        or candidate.get("status") != "PRIVATE_REFERENCE_VALIDATED"
        or candidate.get("repository") != "Approaching-AI/qwen36-gb10-highspeed"
        or candidate.get("public_release") is not False
        or not CANDIDATE_RE.fullmatch(str(candidate.get("candidate_id", "")))
        or not COMMIT_RE.fullmatch(str(candidate.get("git_commit", "")))
        or not isinstance(image, dict)
        or not IMAGE_ID_RE.fullmatch(str(image.get("image_id", "")))
        or not isinstance(hardware, dict)
        or not re.fullmatch(
            r"[0-9a-f]{64}",
            str(hardware.get("device_identity_salt", "")),
        )
        or not isinstance(profiles, list)
    ):
        raise MaterializationError("candidate is not validated or has invalid provenance")
    profile_names = [item.get("profile") for item in profiles if isinstance(item, dict)]
    if profile_names != ["cache-on", "cache-off"]:
        raise MaterializationError("candidate must contain cache-on then cache-off")

    evaluations: dict[str, object] = {}
    for profile in ("cache-on", "cache-off"):
        summary = _read_json(
            _safe_file(run_root, f"{profile}/summary.json"),
            f"{profile} summary",
        )
        environment = _read_json(
            _safe_file(run_root, f"{profile}/environment.json"),
            f"{profile} environment",
        )
        if (
            not isinstance(summary, dict)
            or summary.get("status") != "PRIVATE_REFERENCE_VALIDATED"
            or not isinstance(environment, dict)
            or environment.get("strict_ok") is not True
            or environment.get("issues") not in ([], ())
        ):
            raise MaterializationError(f"{profile} is not a strict validated run")
        rows = _rows(
            _safe_file(run_root, f"{profile}/raw-results.json"),
            profile,
        )
        evaluation = summarize_candidate(rows, cv_limit=0.03)
        if evaluation.status != "PRIVATE_REFERENCE_VALIDATED":
            raise MaterializationError(f"{profile} no longer passes recomputation")
        evaluations[profile] = evaluation.to_dict()

    output.mkdir(parents=True, exist_ok=False)
    copied: list[Path] = []
    for relative in ALLOWLIST:
        source = _safe_file(run_root, relative)
        destination = output.joinpath(*PurePosixPath(relative).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".json":
            write_json(destination, _read_json(source, relative))
        elif source.suffix in {".yaml", ".yml"}:
            value = yaml.safe_load(source.read_text(encoding="utf-8"))
            destination.write_text(
                yaml.safe_dump(value, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        else:
            destination.write_text(redact(source.read_text(encoding="utf-8")), encoding="utf-8")
        copied.append(destination)

    report_lines = [
        "# Private GB10 reference candidate",
        "",
        f"- Candidate: `{candidate['candidate_id']}`",
        "- Status: `PRIVATE_REFERENCE_VALIDATED`",
        "- Public release: `false`",
        f"- Image ID: `{image['image_id']}`",
    ]
    for profile in ("cache-on", "cache-off"):
        evaluation = evaluations[profile]
        report_lines.extend(
            [
                "",
                f"## {profile}",
                f"- medians: `{json.dumps(evaluation['medians'], sort_keys=True)}`",
                f"- cv: `{json.dumps(evaluation['cv'], sort_keys=True)}`",
            ]
        )
    report = output / "report.md"
    report.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    copied.append(report)
    checksum_lines = [
        f"{_sha256_file(path)}  {path.relative_to(output).as_posix()}"
        for path in sorted(copied)
    ]
    (output / "checksums.txt").write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("scan_public_tree.py")),
            "--root",
            str(output),
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        materialize(args.run, args.output)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"private evidence materialization failed: {redact(str(error))}", file=sys.stderr)
        return 1
    return 0
```

The implementation must use `write_json` for rewritten JSON, `yaml.safe_load`/`safe_dump` for model manifests, and `Path.write_text` only inside the newly-created output directory.

- [ ] **Step 4: Make the public-tree scanner reject private run directories**

Add to `tools/scan_public_tree.py` a forbidden generated-directory check for `.data`, `private-runs`, and `private-evidence` anywhere in the scanned repository, while allowing the committed `validation/private-reference/$CANDIDATE_ID` hierarchy. Add this test:

```python
FORBIDDEN_GENERATED_PARTS = {".data", "private-runs", "private-evidence"}


def _walk_candidates(root: Path) -> list[Path]:
    walk_excluded = EXCLUDED_PARTS - FORBIDDEN_GENERATED_PARTS
    return [
        path
        for path in root.rglob("*")
        if not any(
            part in walk_excluded
            for part in path.relative_to(root).parts
        )
    ]
```

At the beginning of the candidate loop in `find_violations`, after computing `relative` and before the current `EXCLUDED_PARTS` skip, add:

```python
        parts = Path(relative).parts
        generated = next(
            (part for part in parts if part in FORBIDDEN_GENERATED_PARTS),
            None,
        )
        if generated is not None:
            violations.append(
                f"{relative}: generated private validation directory "
                f"is forbidden: {generated}"
            )
            continue
```

Then add this test:

```python
def test_scan_rejects_generated_private_validation_directory(
    tmp_path: Path,
) -> None:
    scanner = load_scanner()
    generated = tmp_path / ".data" / "private-runs"
    generated.mkdir(parents=True)
    (generated / "candidate.json").write_text("{}", encoding="utf-8")
    assert any(
        "generated private validation directory" in item
        for item in scanner.find_violations(tmp_path)
    )
```

- [ ] **Step 5: Document the evidence directory**

```markdown
# Private reference evidence

Each child directory is an allowlist-materialized, sanitized Test15 candidate.
It is not a public release and does not prove second-machine reproducibility.
Model weights, image layers, full server logs, private addresses, usernames,
credentials, and raw machine identifiers are forbidden here.
```

Save this as `validation/README.md`.

- [ ] **Step 6: Run materialization and scanner tests**

Run:

```bash
.venv/bin/pytest tests/test_materialize_private_validation.py tests/test_scan_public_tree.py -q
```

Expected: all selected tests pass.

- [ ] **Step 7: Commit evidence controls**

```bash
git add tools/materialize_private_validation.py tests/test_materialize_private_validation.py tools/scan_public_tree.py tests/test_scan_public_tree.py validation/README.md
git commit -m "feat: materialize private validation evidence"
```

### Task 6: Standardize user-facing documentation and private/public boundaries

**Files:**
- Create: `docs/private-validation.md`
- Modify: `README.md`
- Modify: `docs/reproduction.md`
- Modify: `docs/release-process.md`
- Modify: `tests/test_docs_contract.py`

- [ ] **Step 1: Add failing documentation contracts**

```python
# append to tests/test_docs_contract.py
def test_private_validation_docs_keep_candidate_separate_from_release() -> None:
    text = Path("docs/private-validation.md").read_text(encoding="utf-8")
    for value in (
        "validate-private.sh",
        "--model-root",
        "PRIVATE_REFERENCE_VALIDATED",
        "UNRELEASED",
        "ModelScope",
        "不等于公开正式版本",
        "第二台",
    ):
        assert value in text


def test_readme_uses_the_actual_github_repository() -> None:
    text = Path("README.md").read_text(encoding="utf-8")
    assert "git clone https://github.com/Approaching-AI/qwen36-gb10-highspeed.git" in text
    assert "cd qwen36-gb10-highspeed" in text
    assert "STABLE_RELEASE" in text


def test_repository_name_is_standardized() -> None:
    paths = [Path("README.md"), Path("docs/reproduction.md")]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    assert "qwen36-gb10-repro" not in combined
    assert "qwen36-gb10-highspeed" in combined
```

- [ ] **Step 2: Run the contracts and verify they fail**

Run:

```bash
.venv/bin/pytest tests/test_docs_contract.py -v
```

Expected: failures because `docs/private-validation.md` is absent and README still uses the old clone URL variable and directory.

- [ ] **Step 3: Update README and reproduction instructions**

Replace the old clone block with:

```bash
git clone https://github.com/Approaching-AI/qwen36-gb10-highspeed.git
cd qwen36-gb10-highspeed
git checkout "$(cat STABLE_RELEASE)"
```

Keep the surrounding warning that this command is valid only after `STABLE_RELEASE` names a real release. While it remains `UNRELEASED`, point maintainers to `docs/private-validation.md` and do not advertise `reproduce.sh` as currently runnable.

Update every user-facing `cd qwen36-gb10-repro` occurrence in `README.md` and `docs/reproduction.md` to `cd qwen36-gb10-highspeed`. Do not rename the Python distribution or CLI.

- [ ] **Step 4: Write private-validation documentation**

`docs/private-validation.md` must state the exact flow:

````markdown
# 私有首机验证

此流程从私有 GitHub 仓库的干净 `main` clone 构建运行时，并在单台 GB10
上建立三轮候选参考。`PRIVATE_REFERENCE_VALIDATED` 不等于公开正式版本，
也不等于第二台同规格硬件已复现；`STABLE_RELEASE` 继续保持 `UNRELEASED`。

模型不进入 Git 或镜像。Test15 可以复用已有权重并重新计算全部运行必需文件
的 SHA256。社区正式路径仍使用 Hugging Face，网络错误时回退 ModelScope；
私有复用 manifest 不替代正式双源下载证明。

确认使用 NVIDIA 随附的 240W 电源后执行：

```bash
export QWEN36_POWER_SUPPLY_ATTESTED=1
./validate-private.sh --model-root "$MODEL_ROOT" --profiles all
```

验证器要求干净的 `main`、严格 GB10 环境、空闲 GPU、新构建镜像、模型只读
挂载、实际 server state 匹配，以及每个 profile 三轮 CV 不超过 3%。

成功后，将 `.data/private-runs/LATEST` 指向的运行目录交给 materializer：

```bash
RUN_DIR="$(cat .data/private-runs/LATEST)"
CANDIDATE_ID="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidate_id"])' "$RUN_DIR/candidate.json")"
python tools/materialize_private_validation.py \
  --run "$RUN_DIR" \
  --output ".data/private-evidence/$CANDIDATE_ID"
```

只允许提交 materializer 输出。不得提交模型、镜像、完整日志、用户名、
私有地址、访问凭据或原始 machine-id。
````

- [ ] **Step 5: Update release-process boundary**

Add this subsection to `docs/release-process.md`:

```markdown
## 私有首机候选验证

`validate-private.sh` 可以在干净 `main` clone 中复用已存在但重新完整哈希的
模型，并从仓库源码重新构建本地 OCI 镜像。通过后只得到
`PRIVATE_REFERENCE_VALIDATED`，用于建立三轮候选 reference。

本地 image ID 不等于 GHCR registry digest，复用模型 manifest 也不等于
Hugging Face 与 ModelScope 双源下载证明。该状态不能替代 Cosign 签名、
SBOM、构建 provenance、DFlash 法律审查或第二台独立 GB10 的 ±5% 复现。
在所有正式门禁完成前，`STABLE_RELEASE` 必须保持 `UNRELEASED`。
```

- [ ] **Step 6: Run documentation and public-tree tests**

Run:

```bash
.venv/bin/pytest tests/test_docs_contract.py tests/test_scan_public_tree.py -q
python tools/scan_public_tree.py --root .
git diff --check
```

Expected: tests and scanner pass with no output from `git diff --check`.

- [ ] **Step 7: Commit documentation standardization**

```bash
git add README.md docs/private-validation.md docs/reproduction.md docs/release-process.md tests/test_docs_contract.py
git commit -m "docs: standardize private GB10 reproduction workflow"
```

### Task 7: Run the complete local release gate

**Files:**
- Verify all tracked files

- [ ] **Step 1: Install the exact development dependencies**

Run:

```bash
.venv/bin/pip install -e '.[dev]'
```

Expected: exit 0 and `qwen36-repro` plus `qwen36-private-validate` are installed from the current worktree.

- [ ] **Step 2: Run the complete test and static-verification suite**

Run:

```bash
.venv/bin/pytest -q
.venv/bin/python -m compileall -q src tools benchmark
python tools/scan_public_tree.py --root .
git diff --check
actionlint
```

Expected: all tests pass; compileall, scanner, diff check, and actionlint exit 0.

- [ ] **Step 3: Check repository size and forbidden artifacts**

Run:

```bash
test -z "$(find . -path ./.git -prune -o -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.bin' -o -name '*.part' -o -size +25M \) -print)"
test "$(cat STABLE_RELEASE)" = UNRELEASED
git status --short
```

Expected: both `test` commands exit 0 and `git status --short` prints nothing.

- [ ] **Step 4: Review the final diff and commit any verification-only corrections**

Run:

```bash
git log --oneline -8
git status --short
```

Expected: the new implementation commits are visible and the worktree is clean. If a correction was required by a failed gate, first add a failing regression test, make the minimal fix, rerun Step 2, and commit only that correction with a specific `fix:` message.

### Task 8: Create the private GitHub repository from one audited root tree

**Files:**
- No tracked-file changes in the source worktree
- External state: create `Approaching-AI/qwen36-gb10-highspeed` as Private

- [ ] **Step 1: Verify GitHub identity, organization access, and nonexistence**

Run:

```bash
gh auth status
gh api user --jq .login
gh api orgs/Approaching-AI/memberships/$(gh api user --jq .login) --jq .state
if gh repo view Approaching-AI/qwen36-gb10-highspeed >/dev/null 2>&1; then
  echo 'repository already exists; stop without modifying it' >&2
  exit 1
fi
```

Expected: authentication is active, membership state is `active`, and the final check confirms the target does not exist.

- [ ] **Step 2: Create a parentless commit from the exact audited tree**

Run:

```bash
TREE="$(git rev-parse HEAD^{tree})"
ROOT_COMMIT="$(printf '%s\n' 'feat: initialize Qwen3.6 GB10 high-speed reproduction' | git commit-tree "$TREE")"
test "$(git rev-parse "$ROOT_COMMIT^{tree}")" = "$TREE"
test -z "$(git rev-list --parents -n 1 "$ROOT_COMMIT" | cut -s -d' ' -f2-)"
echo "$ROOT_COMMIT"
```

Expected: both `test` commands exit 0 and one new 40-character root commit is printed. The current branch and its local development history remain unchanged.

- [ ] **Step 3: Create the empty private repository**

Run:

```bash
gh repo create Approaching-AI/qwen36-gb10-highspeed \
  --private \
  --description 'Reproducible high-speed Qwen3.6-35B-A3B inference on NVIDIA GB10'
```

Expected: GitHub reports the new repository URL and does not create a README or initial branch.

- [ ] **Step 4: Push only the clean root commit as `main`**

Run:

```bash
git push git@github.com:Approaching-AI/qwen36-gb10-highspeed.git \
  "$ROOT_COMMIT:refs/heads/main"
gh repo edit Approaching-AI/qwen36-gb10-highspeed \
  --default-branch main \
  --add-topic qwen3 \
  --add-topic nvidia-gb10 \
  --add-topic sglang \
  --add-topic inference \
  --add-topic benchmark
```

Expected: push creates `main`; repository metadata is updated.

- [ ] **Step 5: Verify visibility, branch, history, and tree identity through GitHub**

Run:

```bash
gh api repos/Approaching-AI/qwen36-gb10-highspeed \
  --jq '{private,visibility,default_branch,full_name}'
REMOTE_HEAD="$(git ls-remote git@github.com:Approaching-AI/qwen36-gb10-highspeed.git refs/heads/main | cut -f1)"
test "$REMOTE_HEAD" = "$ROOT_COMMIT"
test "$(git rev-list --count "$ROOT_COMMIT")" -eq 1
```

Expected: JSON reports `private: true`, `visibility: "private"`, `default_branch: "main"`; both tests exit 0.

### Task 9: Verify a fresh clone before using Test15

**Files:**
- External clean clone under `$HOME/qwen36-gb10-highspeed`

- [ ] **Step 1: Clone the new private repository into a new local directory**

Run:

```bash
LOCAL_CLONE="$HOME/qwen36-gb10-highspeed"
test ! -e "$LOCAL_CLONE"
git clone git@github.com:Approaching-AI/qwen36-gb10-highspeed.git "$LOCAL_CLONE"
cd "$LOCAL_CLONE"
test "$(git branch --show-current)" = main
test "$(git rev-list --count HEAD)" -eq 1
```

Expected: clean clone succeeds, branch is `main`, and history contains exactly one commit.

- [ ] **Step 2: Run the complete gate from the clean clone**

Run:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q
.venv/bin/python -m compileall -q src tools benchmark
python tools/scan_public_tree.py --root .
git diff --check
actionlint
git status --short
```

Expected: every command exits 0 and `git status --short` prints nothing.

- [ ] **Step 3: Verify GitHub Actions CI**

Run:

```bash
gh run list --repo Approaching-AI/qwen36-gb10-highspeed --limit 5
```

If a push workflow run exists, run:

```bash
RUN_ID="$(gh run list --repo Approaching-AI/qwen36-gb10-highspeed --limit 1 --json databaseId --jq '.[0].databaseId')"
gh run watch "$RUN_ID" --repo Approaching-AI/qwen36-gb10-highspeed --exit-status
```

Expected: the latest applicable CI run concludes successfully. If `ci.yml` is pull-request-only and no run exists, the local complete gate from Step 2 is the required evidence; do not broaden workflow triggers solely to manufacture a run.

### Task 10: Execute the full Test15 validation from the private clone

**Files:**
- External Test15 clone in a unique remote-home-relative directory
- Generated remote `.data/private-runs/` and `.data/private-evidence/`

- [ ] **Step 1: Reconfirm the physical power-supply attestation before setting the flag**

Record explicit operator confirmation that Test15 is using the NVIDIA-supplied 240W adapter. If this fact is not confirmed, do not export `QWEN36_POWER_SUPPLY_ATTESTED=1`; run only diagnostics and stop strict validation.

Expected: the attestation is confirmed before the strict command runs.

- [ ] **Step 2: Open SSH without storing credentials in files or commands**

Set the target only in the controlling shell/session, not in Git:

```bash
test -n "${TEST15_SSH_TARGET:?TEST15_SSH_TARGET must be set outside the repository}"
ssh "$TEST15_SSH_TARGET"
```

Expected: interactive login reaches Test15. Supply authentication only through the SSH prompt; do not place it in shell history, scripts, environment reports, or repository files.

- [ ] **Step 3: Create a unique clean clone and verify prerequisites**

Run on Test15:

```bash
REMOTE_DIR="qwen36-gb10-highspeed-validation-$(date -u +%Y%m%dT%H%M%SZ)"
test ! -e "$REMOTE_DIR"
git clone git@github.com:Approaching-AI/qwen36-gb10-highspeed.git "$REMOTE_DIR"
cd "$REMOTE_DIR"
test "$(git branch --show-current)" = main
test "$(git status --porcelain)" = ""
test -d "$HOME/models/Qwen3.6-35B-A3B"
test -d "$HOME/models/Qwen3.6-35B-A3B-DFlash"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu --format=csv,noheader
docker info --format '{{.Architecture}}'
nvidia-container-cli info | sed -n '1,24p'
```

Expected: clone and model checks succeed; GPU is GB10, Docker is ARM64/aarch64, and NVIDIA container runtime enumerates the device.

- [ ] **Step 4: Run repository tests before any GPU workload**

Run on Test15:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q
.venv/bin/python -m compileall -q src tools benchmark
python tools/scan_public_tree.py --root .
git diff --check
```

Expected: all tests and static checks pass.

- [ ] **Step 5: Run the full private validation**

Run on Test15 only after Step 1 is confirmed:

```bash
export QWEN36_POWER_SUPPLY_ATTESTED=1
./validate-private.sh \
  --model-root "$HOME/models" \
  --profiles all \
  --runs-root .data/private-runs
RUN_DIR="$(cat .data/private-runs/LATEST)"
test -f "$RUN_DIR/candidate.json"
python - "$RUN_DIR/candidate.json" <<'PY'
import json
import sys

candidate = json.load(open(sys.argv[1], encoding="utf-8"))
assert candidate["status"] == "PRIVATE_REFERENCE_VALIDATED"
assert [item["profile"] for item in candidate["profiles"]] == [
    "cache-on",
    "cache-off",
]
print(candidate["candidate_id"])
for item in candidate["profiles"]:
    print(item["profile"], item["evaluation"])
PY
```

Expected: the fresh image build, two full profile runs, and all three-round CV checks pass. The script prints one candidate ID and both candidate evaluations.

- [ ] **Step 6: Verify cleanup and materialize the allowlisted evidence**

Run on Test15:

```bash
test -z "$(docker ps --filter name=qwen36-private --format '{{.ID}}')"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
RUN_DIR="$(cat .data/private-runs/LATEST)"
CANDIDATE_ID="$(python -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["candidate_id"])' "$RUN_DIR/candidate.json")"
EVIDENCE_DIR=".data/private-evidence/$CANDIDATE_ID"
python tools/materialize_private_validation.py \
  --run "$RUN_DIR" \
  --output "$EVIDENCE_DIR"
python tools/scan_public_tree.py --root "$EVIDENCE_DIR"
(cd "$EVIDENCE_DIR" && sha256sum -c checksums.txt)
tar -czf ".data/$CANDIDATE_ID-public-evidence.tar.gz" \
  -C ".data/private-evidence" "$CANDIDATE_ID"
printf '%s\n' "$REMOTE_DIR" "$CANDIDATE_ID"
```

Expected: no validation containers or GPU compute processes remain; scanner and checksums pass; one evidence archive is created under `.data`.

- [ ] **Step 7: Retrieve the public evidence archive without retrieving raw logs or models**

From the controlling machine, using the `REMOTE_DIR` and `CANDIDATE_ID` printed in Step 6:

```bash
test -n "${TEST15_SSH_TARGET:?TEST15_SSH_TARGET must be set}"
test -n "${REMOTE_DIR:?REMOTE_DIR must be set from the Test15 output}"
test -n "${CANDIDATE_ID:?CANDIDATE_ID must be set from the Test15 output}"
scp "$TEST15_SSH_TARGET:$REMOTE_DIR/.data/$CANDIDATE_ID-public-evidence.tar.gz" \
  "$HOME/$CANDIDATE_ID-public-evidence.tar.gz"
```

Expected: exactly one small sanitized archive is retrieved; models, image layers, raw service logs, and the raw run directory remain on Test15.

### Task 11: Commit Test15 evidence and reverify the private repository

**Files:**
- Create: `validation/private-reference/$CANDIDATE_ID/**`
- Modify: repository `main` in the clean local clone

- [ ] **Step 1: Extract into the allowlisted validation hierarchy**

Run from the clean local clone created in Task 9:

```bash
test -n "${CANDIDATE_ID:?CANDIDATE_ID must be set}"
DESTINATION="validation/private-reference/$CANDIDATE_ID"
test ! -e "$DESTINATION"
mkdir -p validation/private-reference
tar -xzf "$HOME/$CANDIDATE_ID-public-evidence.tar.gz" \
  -C validation/private-reference
test -f "$DESTINATION/candidate.json"
```

Expected: one new candidate directory appears and no existing evidence is overwritten.

- [ ] **Step 2: Verify evidence, repository safety, and the full suite**

Run:

```bash
(cd "$DESTINATION" && sha256sum -c checksums.txt)
python tools/scan_public_tree.py --root .
test -z "$(find validation -type f \( -name '*.safetensors' -o -name '*.part' -o -size +25M \) -print)"
.venv/bin/pytest -q
.venv/bin/python -m compileall -q src tools benchmark
git diff --check
actionlint
```

Expected: checksums and all gates pass.

- [ ] **Step 3: Inspect the exact staged evidence and commit**

Run:

```bash
git add "$DESTINATION"
git diff --cached --stat
git diff --cached --check
python tools/scan_public_tree.py --root .
git commit -m "test: record private GB10 reference candidate"
```

Expected: the commit contains only the candidate evidence directory and no generated `.data` content.

- [ ] **Step 4: Push and verify the private remote**

Run:

```bash
git push origin main
gh api repos/Approaching-AI/qwen36-gb10-highspeed \
  --jq '{private,visibility,default_branch,full_name}'
git ls-remote origin refs/heads/main
git status --short
```

Expected: push succeeds; GitHub still reports a private repository with default branch `main`; worktree is clean.

- [ ] **Step 5: Produce the final handoff facts**

Record, without secrets or private addresses:

```bash
git rev-parse HEAD
python - "$DESTINATION/candidate.json" <<'PY'
import json
import sys

candidate = json.load(open(sys.argv[1], encoding="utf-8"))
print(candidate["candidate_id"])
print(candidate["image"]["image_id"])
for profile in candidate["profiles"]:
    evaluation = profile["evaluation"]
    print(profile["profile"], evaluation["medians"], evaluation["cv"])
PY
```

Expected: final commit, candidate ID, local image ID, and both profiles' medians/CVs are available for the user-facing completion report. State explicitly that the repository remains private and `STABLE_RELEASE` remains `UNRELEASED`.

## Self-review checklist

- Spec coverage: Tasks 1–6 implement the clean repository name, strict Test15 config, model reuse with full hashes, fresh image build, two-profile execution, candidate-only metrics, cleanup, sanitization, documentation, and public/private release boundary. Tasks 7–11 verify, publish privately, run Test15, materialize evidence, and reverify GitHub state.
- Model boundary: no task copies weights into Git, image context, artifacts, or evidence. Test15 reuses only the two authorized model directories.
- Supply-chain boundary: local private image ID is never presented as a signed GHCR digest; formal candidate/release workflows remain unchanged.
- Performance boundary: the first stable three-round run creates a candidate reference without self-comparison; ±5% remains a later second-machine gate.
- Privacy boundary: repository files contain no Test15 address, login, password, absolute user home, token, or raw machine ID. SSH target and credentials remain outside Git.
- Failure behavior: every profile stops in `finally`; materialization refuses invalid runs and existing destinations; repository creation stops if the name already exists.
- Type consistency: `PrivateValidationConfig`, `LocalImage`, `CandidateEvaluation`, `run_private_validation`, and `materialize` names are used consistently across tests, implementation, docs, and commands.
