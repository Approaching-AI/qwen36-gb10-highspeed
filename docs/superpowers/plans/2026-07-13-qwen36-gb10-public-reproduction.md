# Qwen3.6-35B-A3B GB10 Public Reproduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a public repository that reproduces the approved cache-on and cache-off Qwen3.6-35B-A3B SGLang profiles on NVIDIA GB10 and verifies TTFT, Prefill, and Decode within ±5% of signed reference results.

**Architecture:** A small Python control-plane package reads an immutable release lock, prepares byte-identical models from Hugging Face or ModelScope, verifies and pulls a GHCR image by digest, starts a selected profile, runs the frozen benchmark, and emits an auditable result. Model weights remain on the host and are mounted read-only; the image contains only the pinned runtime, SGLang modifications, kernels, and tuning configuration.

**Tech Stack:** Python 3.11+, PyYAML 6.0.3, pytest 9.1.1, Bash, Docker Compose v2, SGLang 0.5.12.post1-derived ARM64 runtime, GHCR, Cosign, GitHub Actions.

---

## Scope and file map

The implementation remains one plan because all components participate in one release-lock-driven command. Tasks 1–9 build independently testable control-plane modules; Tasks 10–15 materialize and certify the real GB10 release.

Files created by this plan:

```text
.github/
├── ISSUE_TEMPLATE/reproduction.yml
└── workflows/
    ├── ci.yml
    └── release.yml
.gitignore
LICENSE
NOTICE
README.md
SECURITY.md
STABLE_RELEASE
pyproject.toml
reproduce.sh
benchmark.sh
verify-result.sh
src/qwen36_repro/
├── __init__.py
├── cli.py
├── download.py
├── host.py
├── image.py
├── lockfile.py
├── metrics.py
├── report.py
├── runtime.py
└── sources.py
tests/
├── conftest.py
├── test_benchmark_client.py
├── test_cli.py
├── test_container_contract.py
├── test_docs_contract.py
├── test_download.py
├── test_host.py
├── test_image.py
├── test_import_legacy_evidence.py
├── test_lockfile.py
├── test_make_model_manifest.py
├── test_materialize_release.py
├── test_metrics.py
├── test_report.py
├── test_runtime.py
├── test_scan_public_tree.py
├── test_sources.py
└── test_workflow_policy.py
tools/
├── import_legacy_evidence.py
├── make_model_manifest.py
├── materialize_release.py
└── scan_public_tree.py
container/
├── Dockerfile
├── source-manifest.txt
├── verify_image.py
├── sglang-overlay/
├── moe-config/
├── patches/
└── triton_kernels/
profiles/
├── cache-on/
│   ├── compose.yaml
│   └── profile.yaml
└── cache-off/
    ├── compose.yaml
    └── profile.yaml
benchmark/
├── runner/client.py
└── workloads/
    ├── cache-on.yaml
    ├── cache-on-hit.yaml
    └── cache-off.yaml
reference/gb10/
releases/
docs/
├── benchmark-methodology.md
├── build-from-source.md
├── licenses.md
├── reproduction.md
└── troubleshooting.md
```

Use a dedicated implementation worktree. Keep `.data/`, `.venv/`, and `runs/` outside Git history. Never copy an experiment directory wholesale into the public tree.

### Task 1: Package skeleton and deterministic entry point

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/qwen36_repro/__init__.py`
- Create: `src/qwen36_repro/cli.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write the failing CLI test**

```python
# tests/test_cli.py
from qwen36_repro.cli import build_parser


def test_parser_exposes_required_commands() -> None:
    parser = build_parser()
    help_text = parser.format_help()
    assert "reproduce" in help_text
    assert "benchmark" in help_text
    assert "verify" in help_text
    assert "check-host" in help_text
```

- [ ] **Step 2: Run the test and verify the package does not exist yet**

Run: `python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/pytest tests/test_cli.py -v`

Expected: FAIL during installation or collection because `pyproject.toml` and `qwen36_repro` do not exist.

- [ ] **Step 3: Add package metadata and the minimal parser**

```toml
# pyproject.toml
[build-system]
requires = ["setuptools==80.9.0"]
build-backend = "setuptools.build_meta"

[project]
name = "qwen36-gb10-repro"
version = "0.1.0"
description = "Reproducible Qwen3.6-35B-A3B inference profiles for NVIDIA GB10"
requires-python = ">=3.11"
license = {text = "Apache-2.0"}
dependencies = ["PyYAML==6.0.3"]

[project.optional-dependencies]
dev = ["pytest==9.1.1"]

[project.scripts]
qwen36-repro = "qwen36_repro.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
addopts = "-ra"
testpaths = ["tests"]
```

```gitignore
.data/
.venv/
runs/
__pycache__/
.pytest_cache/
*.pyc
*.part
```

```python
# src/qwen36_repro/__init__.py
__version__ = "0.1.0"
```

```python
# src/qwen36_repro/cli.py
from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qwen36-repro")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("reproduce", "benchmark", "verify", "check-host"):
        subparsers.add_parser(name)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the focused and complete test suites**

Run: `.venv/bin/pip install -e '.[dev]' && .venv/bin/pytest tests/test_cli.py -v && .venv/bin/pytest -q`

Expected: both commands PASS; the full suite reports `1 passed`.

- [ ] **Step 5: Commit the package skeleton**

```bash
git add pyproject.toml .gitignore src tests/test_cli.py
git commit -m "chore: scaffold reproduction control plane"
```

### Task 2: Immutable release-lock parser and validation

**Files:**
- Create: `src/qwen36_repro/lockfile.py`
- Create: `tests/conftest.py`
- Create: `tests/test_lockfile.py`

- [ ] **Step 1: Add a reusable valid lock fixture and failing validation tests**

```python
# tests/conftest.py
from __future__ import annotations

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def valid_lock(tmp_path: Path) -> Path:
    sha = "a" * 64
    revision = "b" * 40
    data = {
        "schema_version": 1,
        "release": "v1.0.0-test",
        "hardware": {
            "os": "linux",
            "architecture": "arm64",
            "accelerator_pattern": "GB10|DGX Spark",
            "driver_pattern": "580\\.00",
            "kernel_pattern": "6\\..*",
            "power_mode_pattern": "MAXN|Maximum",
            "minimum_free_bytes": 1024,
        },
        "models": {
            key: {
                "directory": directory,
                "sources": {
                    "huggingface": {"repo": repo, "revision": revision},
                    "modelscope": {"repo": repo, "revision": revision},
                },
                "files": [{"path": "config.json", "size": 3, "sha256": sha}],
            }
            for key, directory, repo in (
                ("main", "Qwen3.6-35B-A3B", "Qwen/Qwen3.6-35B-A3B"),
                ("draft", "Qwen3.6-35B-A3B-DFlash", "z-lab/Qwen3.6-35B-A3B-DFlash"),
            )
        },
        "profiles": {
            name: {
                "image": {
                    "ref": f"ghcr.io/acme/qwen36@sha256:{sha}",
                    "cosign_identity": "https://github.com/acme/qwen36/.github/workflows/release.yml@refs/tags/v1.0.0-test",
                    "oidc_issuer": "https://token.actions.githubusercontent.com",
                },
                "compose_file": f"profiles/{name}/compose.yaml",
                "health_url": "http://127.0.0.1:30000/health",
                "workload": f"benchmark/workloads/{name}.yaml",
                "workload_sha256": sha,
                **(
                    {
                        "supplemental_workload": "benchmark/workloads/cache-on-hit.yaml",
                        "supplemental_workload_sha256": sha,
                    }
                    if name == "cache-on"
                    else {}
                ),
                "reference": {"ttft_ms": 100.0, "prefill_tps": 200.0, "decode_tps": 50.0},
                "tolerance": 0.05,
                "cv_limit": 0.03,
            }
            for name in ("cache-on", "cache-off")
        },
    }
    path = tmp_path / "release-lock.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path
```

```python
# tests/test_lockfile.py
from pathlib import Path

import pytest
import yaml

from qwen36_repro.lockfile import LockValidationError, load_lock


def test_load_lock_requires_both_profiles(valid_lock: Path) -> None:
    lock = load_lock(valid_lock)
    assert set(lock.profiles) == {"cache-on", "cache-off"}
    assert lock.models["main"].sources["modelscope"].revision == "b" * 40


def test_load_lock_rejects_floating_revision(valid_lock: Path) -> None:
    data = yaml.safe_load(valid_lock.read_text())
    data["models"]["main"]["sources"]["huggingface"]["revision"] = "main"
    valid_lock.write_text(yaml.safe_dump(data))
    with pytest.raises(LockValidationError, match="40-character commit"):
        load_lock(valid_lock)


def test_load_lock_rejects_tag_only_image(valid_lock: Path) -> None:
    data = yaml.safe_load(valid_lock.read_text())
    data["profiles"]["cache-on"]["image"]["ref"] = "ghcr.io/acme/qwen36:latest"
    valid_lock.write_text(yaml.safe_dump(data))
    with pytest.raises(LockValidationError, match="immutable GHCR digest"):
        load_lock(valid_lock)
```

- [ ] **Step 2: Run the tests and verify the parser is missing**

Run: `.venv/bin/pytest tests/test_lockfile.py -v`

Expected: FAIL with `ModuleNotFoundError: qwen36_repro.lockfile`.

- [ ] **Step 3: Implement typed lock parsing and strict invariants**

```python
# src/qwen36_repro/lockfile.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
from typing import Any

import yaml

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_RE = re.compile(r"^ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class LockValidationError(ValueError):
    pass


@dataclass(frozen=True)
class SourceSpec:
    repo: str
    revision: str


@dataclass(frozen=True)
class FileSpec:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelSpec:
    directory: str
    sources: dict[str, SourceSpec]
    files: tuple[FileSpec, ...]


@dataclass(frozen=True)
class ImageSpec:
    ref: str
    cosign_identity: str
    oidc_issuer: str


@dataclass(frozen=True)
class ReferenceSpec:
    ttft_ms: float
    prefill_tps: float
    decode_tps: float


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    image: ImageSpec
    compose_file: str
    health_url: str
    workload: str
    workload_sha256: str
    supplemental_workload: str | None
    supplemental_workload_sha256: str | None
    reference: ReferenceSpec
    tolerance: float
    cv_limit: float


@dataclass(frozen=True)
class HardwareSpec:
    os: str
    architecture: str
    accelerator_pattern: str
    driver_pattern: str
    kernel_pattern: str
    power_mode_pattern: str
    minimum_free_bytes: int


@dataclass(frozen=True)
class ReleaseLock:
    schema_version: int
    release: str
    hardware: HardwareSpec
    models: dict[str, ModelSpec]
    profiles: dict[str, ProfileSpec]


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise LockValidationError(f"{label} must be a mapping")
    return value


def _relative(path: str, label: str) -> str:
    parsed = PurePosixPath(path)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise LockValidationError(f"{label} must be a safe relative path")
    return path


def load_lock(path: Path) -> ReleaseLock:
    raw = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "lock")
    if raw.get("schema_version") != 1:
        raise LockValidationError("schema_version must equal 1")

    hardware_raw = _mapping(raw.get("hardware"), "hardware")
    hardware = HardwareSpec(
        os=str(hardware_raw["os"]),
        architecture=str(hardware_raw["architecture"]),
        accelerator_pattern=str(hardware_raw["accelerator_pattern"]),
        driver_pattern=str(hardware_raw["driver_pattern"]),
        kernel_pattern=str(hardware_raw["kernel_pattern"]),
        power_mode_pattern=str(hardware_raw["power_mode_pattern"]),
        minimum_free_bytes=int(hardware_raw["minimum_free_bytes"]),
    )

    models_raw = _mapping(raw.get("models"), "models")
    if set(models_raw) != {"main", "draft"}:
        raise LockValidationError("models must contain exactly main and draft")
    models: dict[str, ModelSpec] = {}
    for model_name, value in models_raw.items():
        model_raw = _mapping(value, f"models.{model_name}")
        sources_raw = _mapping(model_raw.get("sources"), f"models.{model_name}.sources")
        if set(sources_raw) != {"huggingface", "modelscope"}:
            raise LockValidationError(f"models.{model_name}.sources must contain both public sources")
        sources: dict[str, SourceSpec] = {}
        for source_name, source_value in sources_raw.items():
            source_raw = _mapping(source_value, f"models.{model_name}.sources.{source_name}")
            revision = str(source_raw["revision"])
            if not COMMIT_RE.fullmatch(revision):
                raise LockValidationError(f"{source_name} revision must be a 40-character commit")
            sources[source_name] = SourceSpec(str(source_raw["repo"]), revision)

        files = tuple(
            FileSpec(
                _relative(str(item["path"]), f"models.{model_name}.files.path"),
                int(item["size"]),
                str(item["sha256"]),
            )
            for item in model_raw["files"]
        )
        if not files or len({item.path for item in files}) != len(files):
            raise LockValidationError(f"models.{model_name}.files must be non-empty and unique")
        if any(item.size < 0 or not SHA_RE.fullmatch(item.sha256) for item in files):
            raise LockValidationError(f"models.{model_name}.files contains invalid size or SHA256")
        models[model_name] = ModelSpec(_relative(str(model_raw["directory"]), "model directory"), sources, files)

    profiles_raw = _mapping(raw.get("profiles"), "profiles")
    if set(profiles_raw) != {"cache-on", "cache-off"}:
        raise LockValidationError("profiles must contain exactly cache-on and cache-off")
    profiles: dict[str, ProfileSpec] = {}
    for name, value in profiles_raw.items():
        profile_raw = _mapping(value, f"profiles.{name}")
        image_raw = _mapping(profile_raw["image"], f"profiles.{name}.image")
        image_ref = str(image_raw["ref"])
        if not IMAGE_RE.fullmatch(image_ref):
            raise LockValidationError("image ref must be an immutable GHCR digest")
        reference_raw = _mapping(profile_raw["reference"], f"profiles.{name}.reference")
        reference = ReferenceSpec(*(float(reference_raw[key]) for key in ("ttft_ms", "prefill_tps", "decode_tps")))
        if min(reference.ttft_ms, reference.prefill_tps, reference.decode_tps) <= 0:
            raise LockValidationError("reference metrics must be positive")
        profiles[name] = ProfileSpec(
            name=name,
            image=ImageSpec(image_ref, str(image_raw["cosign_identity"]), str(image_raw["oidc_issuer"])),
            compose_file=_relative(str(profile_raw["compose_file"]), "compose_file"),
            health_url=str(profile_raw["health_url"]),
            workload=_relative(str(profile_raw["workload"]), "workload"),
            workload_sha256=str(profile_raw["workload_sha256"]),
            supplemental_workload=(
                _relative(str(profile_raw["supplemental_workload"]), "supplemental_workload")
                if "supplemental_workload" in profile_raw
                else None
            ),
            supplemental_workload_sha256=(
                str(profile_raw["supplemental_workload_sha256"])
                if "supplemental_workload_sha256" in profile_raw
                else None
            ),
            reference=reference,
            tolerance=float(profile_raw["tolerance"]),
            cv_limit=float(profile_raw["cv_limit"]),
        )
        if profiles[name].tolerance != 0.05 or profiles[name].cv_limit != 0.03:
            raise LockValidationError("release tolerance must be 0.05 and cv_limit must be 0.03")
        if not SHA_RE.fullmatch(profiles[name].workload_sha256):
            raise LockValidationError("workload_sha256 must be a SHA256")
        if name == "cache-on":
            if profiles[name].supplemental_workload is None or not SHA_RE.fullmatch(profiles[name].supplemental_workload_sha256 or ""):
                raise LockValidationError("cache-on must lock the supplemental cache-hit workload")
        elif profiles[name].supplemental_workload is not None:
            raise LockValidationError("cache-off must not define a cache-hit workload")

    return ReleaseLock(1, str(raw["release"]), hardware, models, profiles)
```

- [ ] **Step 4: Run validation tests**

Run: `.venv/bin/pytest tests/test_lockfile.py -v`

Expected: `3 passed`.

- [ ] **Step 5: Commit the release-lock boundary**

```bash
git add src/qwen36_repro/lockfile.py tests/conftest.py tests/test_lockfile.py
git commit -m "feat: validate immutable release locks"
```

### Task 3: Hugging Face and ModelScope source adapters

**Files:**
- Create: `src/qwen36_repro/sources.py`
- Create: `tests/test_sources.py`

- [ ] **Step 1: Write exact URL and fallback-order tests**

```python
# tests/test_sources.py
from qwen36_repro.lockfile import SourceSpec
from qwen36_repro.sources import build_url, source_order


def test_build_huggingface_url_encodes_revision_and_path() -> None:
    source = SourceSpec("Qwen/Qwen3.6-35B-A3B", "a" * 40)
    assert build_url("huggingface", source, "sub dir/config.json") == (
        "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/"
        + "a" * 40
        + "/sub%20dir/config.json"
    )


def test_build_modelscope_url_uses_pinned_revision() -> None:
    source = SourceSpec("z-lab/Qwen3.6-35B-A3B-DFlash", "b" * 40)
    url = build_url("modelscope", source, "model.safetensors")
    assert "Revision=" + "b" * 40 in url
    assert "FilePath=model.safetensors" in url


def test_source_order_is_explicit() -> None:
    assert source_order("auto") == ("huggingface", "modelscope")
    assert source_order("huggingface") == ("huggingface",)
    assert source_order("modelscope") == ("modelscope",)
```

- [ ] **Step 2: Run the test and verify the module is missing**

Run: `.venv/bin/pytest tests/test_sources.py -v`

Expected: FAIL with `ModuleNotFoundError: qwen36_repro.sources`.

- [ ] **Step 3: Implement the adapters without floating endpoints**

```python
# src/qwen36_repro/sources.py
from __future__ import annotations

from urllib.parse import quote, urlencode

from .lockfile import SourceSpec


def source_order(mode: str) -> tuple[str, ...]:
    choices = {
        "auto": ("huggingface", "modelscope"),
        "huggingface": ("huggingface",),
        "modelscope": ("modelscope",),
    }
    try:
        return choices[mode]
    except KeyError as error:
        raise ValueError(f"unknown model source mode: {mode}") from error


def build_url(kind: str, source: SourceSpec, file_path: str) -> str:
    repo = quote(source.repo, safe="/")
    revision = quote(source.revision, safe="")
    path = quote(file_path, safe="/")
    if kind == "huggingface":
        return f"https://huggingface.co/{repo}/resolve/{revision}/{path}"
    if kind == "modelscope":
        query = urlencode({"Revision": source.revision, "FilePath": file_path})
        return f"https://modelscope.cn/api/v1/models/{repo}/repo?{query}"
    raise ValueError(f"unknown model source kind: {kind}")
```

- [ ] **Step 4: Run the source adapter tests**

Run: `.venv/bin/pytest tests/test_sources.py -v`

Expected: `3 passed`.

- [ ] **Step 5: Commit source adapters**

```bash
git add src/qwen36_repro/sources.py tests/test_sources.py
git commit -m "feat: add pinned model source adapters"
```

### Task 4: Resumable, hash-verified dual-source downloader

**Files:**
- Create: `src/qwen36_repro/download.py`
- Create: `tests/test_download.py`

- [ ] **Step 1: Write failure-first tests for reuse, resume, and fallback**

```python
# tests/test_download.py
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

from qwen36_repro.download import download_model
from qwen36_repro.lockfile import FileSpec, ModelSpec, SourceSpec


class Response(BytesIO):
    def __init__(self, payload: bytes, status: int = 200) -> None:
        super().__init__(payload)
        self.status = status

    def __enter__(self) -> "Response":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def model_for(payload: bytes) -> ModelSpec:
    return ModelSpec(
        directory="model",
        sources={
            "huggingface": SourceSpec("org/model", "a" * 40),
            "modelscope": SourceSpec("org/model", "b" * 40),
        },
        files=(FileSpec("weights.bin", len(payload), sha256(payload).hexdigest()),),
    )


def test_download_falls_back_and_records_source(tmp_path: Path) -> None:
    payload = b"correct bytes"
    calls: list[str] = []

    def opener(request: object, timeout: int) -> Response:
        url = request.full_url  # type: ignore[attr-defined]
        calls.append(url)
        if "huggingface.co" in url:
            raise OSError("network unavailable")
        return Response(payload)

    records = download_model(model_for(payload), tmp_path, "auto", opener=opener, retries=1)
    assert (tmp_path / "model/weights.bin").read_bytes() == payload
    assert records[0].source == "modelscope"
    assert len(calls) == 2


def test_download_reuses_verified_file(tmp_path: Path) -> None:
    payload = b"already complete"
    target = tmp_path / "model/weights.bin"
    target.parent.mkdir()
    target.write_bytes(payload)
    records = download_model(
        model_for(payload),
        tmp_path,
        "auto",
        opener=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("network used")),
    )
    assert records[0].source == "existing"
```

- [ ] **Step 2: Run the tests and confirm downloader import failure**

Run: `.venv/bin/pytest tests/test_download.py -v`

Expected: FAIL with `ModuleNotFoundError: qwen36_repro.download`.

- [ ] **Step 3: Implement atomic per-file download and final verification**

```python
# src/qwen36_repro/download.py
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import time
from typing import Callable, Protocol
from urllib.request import Request, urlopen

from .lockfile import FileSpec, ModelSpec
from .sources import build_url, source_order


class OpenResponse(Protocol):
    status: int
    def read(self, size: int = -1) -> bytes: ...
    def __enter__(self) -> "OpenResponse": ...
    def __exit__(self, *args: object) -> None: ...


OpenUrl = Callable[..., OpenResponse]


@dataclass(frozen=True)
class DownloadRecord:
    path: str
    source: str
    size: int
    sha256: str


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid(path: Path, spec: FileSpec) -> bool:
    return path.is_file() and path.stat().st_size == spec.size and file_sha256(path) == spec.sha256


def _fetch(url: str, part: Path, opener: OpenUrl, timeout: int) -> None:
    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "qwen36-gb10-repro/0.1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(url, headers=headers)
    with opener(request, timeout=timeout) as response:
        append = offset > 0 and response.status == 206
        with part.open("ab" if append else "wb") as handle:
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)


def download_model(
    model: ModelSpec,
    models_root: Path,
    mode: str,
    *,
    opener: OpenUrl = urlopen,
    retries: int = 3,
    timeout: int = 60,
) -> list[DownloadRecord]:
    destination = models_root / model.directory
    destination.mkdir(parents=True, exist_ok=True)
    records: list[DownloadRecord] = []
    for spec in model.files:
        target = destination / spec.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if _valid(target, spec):
            records.append(DownloadRecord(spec.path, "existing", spec.size, spec.sha256))
            continue
        target.unlink(missing_ok=True)
        part = target.with_name(target.name + ".part")
        errors: list[str] = []
        selected_source: str | None = None
        for source_name in source_order(mode):
            url = build_url(source_name, model.sources[source_name], spec.path)
            for attempt in range(1, retries + 1):
                try:
                    _fetch(url, part, opener, timeout)
                    if _valid(part, spec):
                        part.replace(target)
                        selected_source = source_name
                        break
                    errors.append(f"{source_name} attempt {attempt}: checksum mismatch")
                    part.unlink(missing_ok=True)
                except (OSError, TimeoutError) as error:
                    errors.append(f"{source_name} attempt {attempt}: {error}")
                    if attempt < retries:
                        time.sleep(min(2 ** (attempt - 1), 4))
            if selected_source:
                break
        if selected_source is None:
            raise RuntimeError(f"unable to download {spec.path}: {'; '.join(errors)}")
        records.append(DownloadRecord(spec.path, selected_source, spec.size, spec.sha256))
    if any(not _valid(destination / spec.path, spec) for spec in model.files):
        raise RuntimeError(f"final model verification failed: {model.directory}")
    return records
```

- [ ] **Step 4: Run focused and regression tests**

Run: `.venv/bin/pytest tests/test_download.py tests/test_sources.py tests/test_lockfile.py -v`

Expected: all tests PASS.

- [ ] **Step 5: Commit the downloader**

```bash
git add src/qwen36_repro/download.py tests/test_download.py
git commit -m "feat: download byte-identical models with fallback"
```

### Task 5: Strict GB10 host preflight

**Files:**
- Create: `src/qwen36_repro/host.py`
- Create: `tests/test_host.py`

- [ ] **Step 1: Write deterministic probe tests using an injected command runner**

```python
# tests/test_host.py
from pathlib import Path

from qwen36_repro.host import probe_host
from qwen36_repro.lockfile import HardwareSpec


def test_probe_host_accepts_idle_arm64_gb10(tmp_path: Path) -> None:
    outputs = {
        ("docker", "info", "--format", "{{.Architecture}}"): "aarch64\n",
        ("nvidia-smi", "--query-gpu=name,driver_version,memory.total,temperature.gpu", "--format=csv,noheader,nounits"): "NVIDIA GB10, 580.00, 122880, 45\n",
        ("nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"): "",
        ("/usr/sbin/nvpmodel", "-q"): "NV Power Mode: MAXN\n0\n",
    }
    report = probe_host(
        HardwareSpec("linux", "arm64", "GB10|DGX Spark", "580\\.00", "6\\..*", "MAXN|Maximum", 1),
        tmp_path,
        runner=lambda command: outputs[tuple(command)],
        system="Linux",
        machine="aarch64",
        kernel="6.8.0",
    )
    assert report.strict_ok
    assert report.issues == ()


def test_probe_host_rejects_active_gpu_process(tmp_path: Path) -> None:
    def runner(command: list[str]) -> str:
        if "--query-compute-apps=pid,process_name" in command:
            return "1234, python\n"
        if command[:2] == ["docker", "info"]:
            return "aarch64\n"
        if "--query-gpu=name,driver_version,memory.total,temperature.gpu" in command:
            return "NVIDIA GB10, 580.00, 122880, 45\n"
        return "Power Mode : MAXN\n"

    report = probe_host(
        HardwareSpec("linux", "arm64", "GB10", "580\\.00", "6\\..*", "MAXN", 1),
        tmp_path,
        runner=runner,
        system="Linux",
        machine="aarch64",
        kernel="6.8.0",
    )
    assert not report.strict_ok
    assert "active GPU process" in report.issues[0]
```

- [ ] **Step 2: Run the tests and observe the missing host module**

Run: `.venv/bin/pytest tests/test_host.py -v`

Expected: FAIL with `ModuleNotFoundError: qwen36_repro.host`.

- [ ] **Step 3: Implement non-mutating probes and a machine-readable report**

```python
# src/qwen36_repro/host.py
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import platform
import re
import shutil
import subprocess
from typing import Callable

from .lockfile import HardwareSpec

Runner = Callable[[list[str]], str]


@dataclass(frozen=True)
class HostReport:
    strict_ok: bool
    os: str
    architecture: str
    kernel: str
    docker_architecture: str
    accelerator: str
    driver: str
    memory_mib: int
    temperature_c: int
    power_excerpt: str
    free_bytes: int
    issues: tuple[str, ...]

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout


def probe_host(
    spec: HardwareSpec,
    data_root: Path,
    *,
    runner: Runner = _run,
    system: str | None = None,
    machine: str | None = None,
    kernel: str | None = None,
) -> HostReport:
    actual_os = (system or platform.system()).lower()
    actual_machine = (machine or platform.machine()).lower()
    actual_kernel = kernel or platform.release()
    issues: list[str] = []
    if actual_os != spec.os:
        issues.append(f"operating system mismatch: {actual_os}")
    if actual_machine not in {spec.architecture, "aarch64" if spec.architecture == "arm64" else spec.architecture}:
        issues.append(f"architecture mismatch: {actual_machine}")
    docker_arch = runner(["docker", "info", "--format", "{{.Architecture}}"]).strip()
    if docker_arch not in {"arm64", "aarch64"}:
        issues.append(f"Docker architecture mismatch: {docker_arch}")
    gpu_line = runner([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]).splitlines()[0]
    accelerator, driver, memory, temperature = [item.strip() for item in gpu_line.split(",")]
    if not re.search(spec.accelerator_pattern, accelerator):
        issues.append(f"accelerator mismatch: {accelerator}")
    if not re.fullmatch(spec.driver_pattern, driver):
        issues.append(f"driver mismatch: {driver}")
    if not re.fullmatch(spec.kernel_pattern, actual_kernel):
        issues.append(f"kernel mismatch: {actual_kernel}")
    active = runner(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]).strip()
    if active:
        issues.append(f"active GPU process detected: {active}")
    power = runner(["/usr/sbin/nvpmodel", "-q"])
    if not re.search(spec.power_mode_pattern, power, re.IGNORECASE):
        issues.append("required power mode was not detected")
    data_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(data_root).free
    if free_bytes < spec.minimum_free_bytes:
        issues.append(f"insufficient disk: {free_bytes} bytes free")
    return HostReport(
        strict_ok=not issues,
        os=actual_os,
        architecture=actual_machine,
        kernel=actual_kernel,
        docker_architecture=docker_arch,
        accelerator=accelerator,
        driver=driver,
        memory_mib=int(memory),
        temperature_c=int(temperature),
        power_excerpt=" ".join(line.strip() for line in power.splitlines() if line.strip())[:1000],
        free_bytes=free_bytes,
        issues=tuple(issues),
    )
```

- [ ] **Step 4: Run host tests**

Run: `.venv/bin/pytest tests/test_host.py -v`

Expected: `2 passed`.

- [ ] **Step 5: Commit preflight support**

```bash
git add src/qwen36_repro/host.py tests/test_host.py
git commit -m "feat: add strict GB10 preflight"
```

### Task 6: Signed image pull and runtime lifecycle

**Files:**
- Create: `src/qwen36_repro/image.py`
- Create: `src/qwen36_repro/runtime.py`
- Create: `tests/test_image.py`
- Create: `tests/test_runtime.py`

- [ ] **Step 1: Write tests for digest enforcement, Cosign, read-only mounts, and cleanup**

```python
# tests/test_image.py
from qwen36_repro.image import ensure_image
from qwen36_repro.lockfile import ImageSpec


def test_ensure_image_verifies_before_pull() -> None:
    commands: list[list[str]] = []
    image = ImageSpec("ghcr.io/acme/qwen36@sha256:" + "a" * 64, "identity", "issuer")

    def runner(command: list[str]) -> str:
        commands.append(command)
        return "verified" if command[0] == "cosign" else image.ref

    ensure_image(image, runner=runner)
    assert commands[0][:2] == ["cosign", "verify"]
    assert commands[1] == ["docker", "pull", image.ref]
    assert commands[2][:3] == ["docker", "image", "inspect"]
```

```python
# tests/test_runtime.py
from pathlib import Path

from qwen36_repro.runtime import runtime_environment


def test_runtime_environment_uses_read_only_model_paths(tmp_path: Path) -> None:
    (tmp_path / "main").mkdir()
    (tmp_path / "draft").mkdir()
    env = runtime_environment(
        "ghcr.io/acme/qwen36@sha256:" + "a" * 64,
        tmp_path / "main",
        tmp_path / "draft",
        tmp_path / "run",
    )
    assert env["MAIN_MODEL_DIR"].endswith("/main")
    assert env["DRAFT_MODEL_DIR"].endswith("/draft")
    assert env["IMAGE_REF"].startswith("ghcr.io/")
```

- [ ] **Step 2: Run tests and verify both modules are absent**

Run: `.venv/bin/pytest tests/test_image.py tests/test_runtime.py -v`

Expected: FAIL during collection.

- [ ] **Step 3: Implement exact image verification and Compose lifecycle**

```python
# src/qwen36_repro/image.py
from __future__ import annotations

import json
import subprocess
from typing import Callable

from .lockfile import ImageSpec

Runner = Callable[[list[str]], str]


def _run(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout


def ensure_image(image: ImageSpec, *, runner: Runner = _run) -> None:
    runner([
        "cosign", "verify",
        "--certificate-identity", image.cosign_identity,
        "--certificate-oidc-issuer", image.oidc_issuer,
        image.ref,
    ])
    runner(["docker", "pull", image.ref])
    digests_raw = runner(["docker", "image", "inspect", image.ref, "--format", "{{json .RepoDigests}}"])
    digests = json.loads(digests_raw) if digests_raw.lstrip().startswith("[") else [digests_raw.strip()]
    expected_digest = image.ref.rsplit("@", 1)[1]
    if not any(expected_digest in item for item in digests):
        raise RuntimeError(f"pulled image does not expose expected digest {expected_digest}")
```

```python
# src/qwen36_repro/runtime.py
from __future__ import annotations

from pathlib import Path
import os
import subprocess
import time
from typing import Callable
from urllib.request import urlopen


def runtime_environment(image_ref: str, main: Path, draft: Path, run_dir: Path) -> dict[str, str]:
    for path in (main, draft):
        if not path.is_dir():
            raise FileNotFoundError(path)
    run_dir.mkdir(parents=True, exist_ok=True)
    return {
        "IMAGE_REF": image_ref,
        "MAIN_MODEL_DIR": str(main.resolve()),
        "DRAFT_MODEL_DIR": str(draft.resolve()),
        "RUN_DIR": str(run_dir.resolve()),
    }


def compose_command(compose_file: Path, project: str, action: str) -> list[str]:
    base = ["docker", "compose", "-p", project, "-f", str(compose_file)]
    return base + (["up", "-d", "--remove-orphans"] if action == "up" else ["down", "--remove-orphans"])


def start(compose_file: Path, project: str, env: dict[str, str], health_url: str, timeout: int = 900) -> None:
    subprocess.run(compose_command(compose_file, project, "up"), check=True, env=os.environ | env)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urlopen(health_url, timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"service did not become healthy: {health_url}")


def stop(compose_file: Path, project: str, env: dict[str, str]) -> None:
    subprocess.run(compose_command(compose_file, project, "down"), check=False, env=os.environ | env)
```

- [ ] **Step 4: Run both suites**

Run: `.venv/bin/pytest tests/test_image.py tests/test_runtime.py -v`.

Expected: `2 passed`.

- [ ] **Step 5: Commit image and runtime modules**

```bash
git add src/qwen36_repro/image.py src/qwen36_repro/runtime.py tests/test_image.py tests/test_runtime.py
git commit -m "feat: verify image and manage profile runtime"
```

### Task 7: Frozen streaming benchmark client

**Files:**
- Create: `benchmark/runner/client.py`
- Create: `tests/test_benchmark_client.py`

- [ ] **Step 1: Write a deterministic SSE timing test with an injected clock**

```python
# tests/test_benchmark_client.py
import importlib.util
from io import BytesIO
from pathlib import Path


def load_client():
    path = Path("benchmark/runner/client.py")
    spec = importlib.util.spec_from_file_location("bench_client", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_measure_stream_uses_first_token_and_usage() -> None:
    client = load_client()
    response = BytesIO(
        b'data: {"choices":[{"text":"A"}]}\n\n'
        b'data: {"choices":[{"text":"B"}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":2}}\n\n'
        b'data: [DONE]\n\n'
    )
    ticks = iter((0, 1_000_000_000, 3_000_000_000))
    sample = client.consume_stream(response, clock=lambda: next(ticks))
    assert sample["ttft_ms"] == 1000.0
    assert sample["prefill_tps"] == 100.0
    assert sample["decode_tps"] == 0.5
```

- [ ] **Step 2: Run the test and confirm the runner does not exist**

Run: `.venv/bin/pytest tests/test_benchmark_client.py -v`

Expected: FAIL because `benchmark/runner/client.py` is absent.

- [ ] **Step 3: Implement the locked metric formulas and workload execution**

```python
# benchmark/runner/client.py
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import BinaryIO, Callable
from urllib.request import Request, urlopen

import yaml


def consume_stream(
    response: BinaryIO,
    *,
    started_ns: int | None = None,
    clock: Callable[[], int] = time.monotonic_ns,
) -> dict[str, float | int]:
    started = clock() if started_ns is None else started_ns
    first_token: int | None = None
    usage: dict[str, int] | None = None
    for line in response:
        if not line.startswith(b"data: "):
            continue
        payload = line[6:].strip()
        if payload == b"[DONE]":
            break
        event = json.loads(payload)
        choices = event.get("choices", [])
        if first_token is None and any(choice.get("text") or choice.get("delta", {}).get("content") for choice in choices):
            first_token = clock()
        if event.get("usage"):
            usage = event["usage"]
    ended = clock()
    if first_token is None or usage is None:
        raise RuntimeError("stream omitted first token or final usage")
    ttft_s = (first_token - started) / 1_000_000_000
    decode_s = (ended - first_token) / 1_000_000_000
    prompt_tokens = int(usage["prompt_tokens"])
    completion_tokens = int(usage["completion_tokens"])
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft_s * 1000,
        "prefill_tps": prompt_tokens / ttft_s,
        "decode_tps": max(completion_tokens - 1, 0) / decode_s if decode_s else 0.0,
    }


def measure(endpoint: str, request_data: dict[str, object]) -> dict[str, float | int]:
    timeout = int(request_data.get("timeout_seconds", 900))
    payload = {key: value for key, value in request_data.items() if key != "timeout_seconds"}
    payload |= {"stream": True, "stream_options": {"include_usage": True}}
    request = Request(endpoint, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    started = time.monotonic_ns()
    with urlopen(request, timeout=timeout) as response:
        return consume_stream(response, started_ns=started)


def clear_cache(url: str) -> None:
    request = Request(url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"cache clear failed with HTTP {response.status}")


def run(workload: dict[str, object]) -> list[dict[str, object]]:
    endpoint = str(workload["endpoint"])
    requests = list(workload["requests"])
    warmup_requests = list(workload["warmup_requests"])
    clear_cache_url = str(workload["clear_cache_url"])
    concurrency = int(workload["concurrency"])
    warmup_keys = {json.dumps(item, sort_keys=True) for item in warmup_requests}
    request_keys = {json.dumps(item, sort_keys=True) for item in requests}
    if warmup_keys & request_keys:
        raise ValueError("warmup and measured requests must be distinct")
    rows: list[dict[str, object]] = []
    for round_number in range(1, 4):
        clear_cache(clear_cache_url)
        for request_data in warmup_requests:
            measure(endpoint, request_data)
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            samples = list(executor.map(lambda item: measure(endpoint, item), requests))
        rows.extend({"round": round_number, "request": index, **sample} for index, sample in enumerate(samples))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workload = yaml.safe_load(args.workload.read_text(encoding="utf-8"))
    rows = run(workload)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the benchmark client test**

Run: `.venv/bin/pytest tests/test_benchmark_client.py -v`

Expected: `1 passed`.

- [ ] **Step 5: Commit the benchmark client**

```bash
git add benchmark/runner/client.py tests/test_benchmark_client.py
git commit -m "feat: add frozen streaming benchmark client"
```

### Task 8: Statistical verifier, statuses, and redacted reports

**Files:**
- Create: `src/qwen36_repro/metrics.py`
- Create: `src/qwen36_repro/report.py`
- Create: `tests/test_metrics.py`
- Create: `tests/test_report.py`

- [ ] **Step 1: Write tests for all five result statuses and secret redaction**

```python
# tests/test_metrics.py
from qwen36_repro.lockfile import ReferenceSpec
from qwen36_repro.metrics import evaluate


REFERENCE = ReferenceSpec(100.0, 200.0, 50.0)


def rows(ttft: float, prefill: float, decode: float):
    return [
        {"round": round_number, "ttft_ms": ttft, "prefill_tps": prefill, "decode_tps": decode}
        for round_number in (1, 2, 3)
    ]


def test_reproduced_within_five_percent() -> None:
    assert evaluate(rows(102, 198, 49), REFERENCE, 0.05, 0.03).status == "REPRODUCED"


def test_regression_fails() -> None:
    assert evaluate(rows(110, 180, 45), REFERENCE, 0.05, 0.03).status == "NOT_REPRODUCED"


def test_all_better_divergence_is_not_strict_reproduction() -> None:
    assert evaluate(rows(90, 220, 56), REFERENCE, 0.05, 0.03).status == "PERFORMANCE_PASS_BASELINE_DIVERGENCE"
```

```python
# tests/test_report.py
from qwen36_repro.report import redact


def test_redact_removes_tokens_ips_and_home_paths() -> None:
    value = "token=hf_abcdefghijklmnopqrstuvwxyz 192.168.1.2 /home/alice/models"
    cleaned = redact(value)
    assert "hf_" not in cleaned
    assert "192.168" not in cleaned
    assert "/home/alice" not in cleaned
```

- [ ] **Step 2: Run tests and verify both modules are missing**

Run: `.venv/bin/pytest tests/test_metrics.py tests/test_report.py -v`

Expected: FAIL during collection.

- [ ] **Step 3: Implement medians, CV invalidation, direction-aware divergence, and redaction**

```python
# src/qwen36_repro/metrics.py
from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import fmean, median, pstdev

from .lockfile import ReferenceSpec


@dataclass(frozen=True)
class Evaluation:
    status: str
    medians: dict[str, float]
    cv: dict[str, float]
    ratios: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate(rows: list[dict[str, float]], reference: ReferenceSpec, tolerance: float, cv_limit: float) -> Evaluation:
    metric_names = ("ttft_ms", "prefill_tps", "decode_tps")
    by_round = {
        metric: [median([float(row[metric]) for row in rows if int(row["round"]) == round_number]) for round_number in (1, 2, 3)]
        for metric in metric_names
    }
    medians = {metric: median(values) for metric, values in by_round.items()}
    cv = {metric: pstdev(values) / fmean(values) if fmean(values) else float("inf") for metric, values in by_round.items()}
    ratios = {
        "ttft_ms": medians["ttft_ms"] / reference.ttft_ms,
        "prefill_tps": medians["prefill_tps"] / reference.prefill_tps,
        "decode_tps": medians["decode_tps"] / reference.decode_tps,
    }
    if any(value > cv_limit for value in cv.values()):
        status = "INVALID_RUN"
    elif all(abs(value - 1.0) <= tolerance for value in ratios.values()):
        status = "REPRODUCED"
    else:
        no_regression = ratios["ttft_ms"] <= 1 + tolerance and ratios["prefill_tps"] >= 1 - tolerance and ratios["decode_tps"] >= 1 - tolerance
        materially_better = ratios["ttft_ms"] < 1 - tolerance or ratios["prefill_tps"] > 1 + tolerance or ratios["decode_tps"] > 1 + tolerance
        status = "PERFORMANCE_PASS_BASELINE_DIVERGENCE" if no_regression and materially_better else "NOT_REPRODUCED"
    return Evaluation(status, medians, cv, ratios)
```

```python
# src/qwen36_repro/report.py
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

TOKEN_RE = re.compile(r"(?:hf_|ghp_|github_pat_)[A-Za-z0-9_]+")
IP_RE = re.compile(r"\b(?:10|127|172\.(?:1[6-9]|2\d|3[01])|192\.168)(?:\.\d{1,3}){2,3}\b")
HOME_RE = re.compile(r"/(?:home|Users)/[^/\s]+")


def redact(value: str) -> str:
    value = TOKEN_RE.sub("[REDACTED_TOKEN]", value)
    value = IP_RE.sub("[REDACTED_IP]", value)
    return HOME_RE.sub("[REDACTED_HOME]", value)


def redact_tree(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [redact_tree(item) for item in value]
    if isinstance(value, dict):
        return {str(key): redact_tree(item) for key, item in value.items()}
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(redact_tree(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")
```

- [ ] **Step 4: Run verifier and redaction tests**

Run: `.venv/bin/pytest tests/test_metrics.py tests/test_report.py -v`

Expected: all tests PASS.

- [ ] **Step 5: Add explicit tests for `INVALID_RUN` and `COMPATIBILITY_RUN` at the orchestration boundary**

Add one high-variance fixture to `tests/test_metrics.py` and assert `INVALID_RUN`. Reserve `COMPATIBILITY_RUN` for Task 9, where a non-strict host report overrides a performance result.

Run: `.venv/bin/pytest tests/test_metrics.py -v`

Expected: all metric status tests PASS.

- [ ] **Step 6: Commit metrics and reporting**

```bash
git add src/qwen36_repro/metrics.py src/qwen36_repro/report.py tests/test_metrics.py tests/test_report.py
git commit -m "feat: verify performance and redact reports"
```

### Task 9: End-to-end orchestrator and shell commands

**Files:**
- Modify: `src/qwen36_repro/cli.py`
- Create: `reproduce.sh`
- Create: `benchmark.sh`
- Create: `verify-result.sh`
- Create: `STABLE_RELEASE`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Write parser tests for profile, release, model root, source, and verify mode**

```python
# append to tests/test_cli.py
def test_reproduce_parser_has_public_contract() -> None:
    args = build_parser().parse_args([
        "reproduce", "cache-on", "--release", "v1.0.0", "--source", "modelscope", "--model-root", "/models", "--verify"
    ])
    assert args.profile == "cache-on"
    assert args.release == "v1.0.0"
    assert args.source == "modelscope"
    assert args.verify is True
```

- [ ] **Step 2: Run the test and confirm current parser rejects options**

Run: `.venv/bin/pytest tests/test_cli.py::test_reproduce_parser_has_public_contract -v`

Expected: FAIL with an argparse error.

- [ ] **Step 3: Expand the parser and isolate orchestration behind injectable functions**

Implement these exact CLI signatures in `src/qwen36_repro/cli.py`:

```python
def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("profile", choices=("cache-on", "cache-off"))
    parser.add_argument("--release")
    parser.add_argument("--source", choices=("auto", "huggingface", "modelscope"), default="auto")
    parser.add_argument("--model-root", type=Path, default=Path(".data/models"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qwen36-repro")
    subparsers = parser.add_subparsers(dest="command", required=True)
    reproduce = subparsers.add_parser("reproduce")
    add_common(reproduce)
    reproduce.add_argument("--verify", action="store_true")
    benchmark = subparsers.add_parser("benchmark")
    add_common(benchmark)
    verify = subparsers.add_parser("verify")
    verify.add_argument("result_dir", type=Path)
    host = subparsers.add_parser("check-host")
    host.add_argument("--release")
    return parser
```

Add `resolve_release()` that reads `STABLE_RELEASE` when `--release` is absent. Add `run_reproduce()` that performs, in this order: lock load, host probe, strict-mode decision, model downloads, image verification, runtime start, core benchmark subprocess, cache-on supplemental hit benchmark when applicable, evaluation, report writing, and runtime cleanup in `finally`. Supplemental results use a separate report key and never enter `metrics.evaluate`. Return exit code 0 only for `REPRODUCED`, `PERFORMANCE_PASS_BASELINE_DIVERGENCE`, or an explicitly requested compatibility run; return 2 for `INVALID_RUN` and 1 for other failures.

- [ ] **Step 4: Add thin bootstrap wrappers**

```bash
#!/usr/bin/env bash
# reproduce.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$root/.venv/bin/qwen36-repro" ]]; then
  python3 -m venv "$root/.venv"
  "$root/.venv/bin/pip" install "$root"
fi
exec "$root/.venv/bin/qwen36-repro" reproduce "$@"
```

Create `benchmark.sh` and `verify-result.sh` with the same bootstrap and final commands `benchmark "$@"` and `verify "$@"`. Write `v1.0.0` plus a newline to `STABLE_RELEASE`. Mark all three scripts executable.

- [ ] **Step 5: Add orchestration tests with every external function monkeypatched**

Test that call order is `load → preflight → download main → download draft → image → start → benchmark → evaluate → stop`, that `stop` runs after a benchmark exception, and that a non-strict report forces `COMPATIBILITY_RUN` unless `--verify` was requested.

Run: `.venv/bin/pytest tests/test_cli.py -v`

Expected: all CLI and orchestration tests PASS.

- [ ] **Step 6: Run the complete CPU-only suite and commit**

Run: `.venv/bin/pytest -q`

Expected: all tests PASS with no network, Docker, model, or GPU access.

```bash
git add src/qwen36_repro/cli.py tests/test_cli.py reproduce.sh benchmark.sh verify-result.sh STABLE_RELEASE
git commit -m "feat: orchestrate one-command reproduction"
```

### Task 10: Legacy evidence importer and public-tree safety gate

**Files:**
- Create: `tools/import_legacy_evidence.py`
- Create: `tools/scan_public_tree.py`
- Create: `benchmark/workloads/cache-on.yaml`
- Create: `benchmark/workloads/cache-on-hit.yaml`
- Create: `benchmark/workloads/cache-off.yaml`
- Create: `tests/test_import_legacy_evidence.py`
- Create: `tests/test_scan_public_tree.py`

- [ ] **Step 1: Define the private input contract without recording private paths**

The importer accepts three files stored under ignored `.data/import/`:

1. `cache-on.inspect.json` from `docker inspect` of the formal R5ax container.
2. `cache-off.inspect.json` from `docker inspect` of the formal R5ee container.
3. `legacy-results.tar.gz` containing the two formal benchmark result directories and the derived image build audit.

Capture these on the experiment host using environment variables rather than committing hostnames or absolute paths:

```bash
test -n "${CACHE_ON_CONTAINER:?set CACHE_ON_CONTAINER}"
test -n "${CACHE_OFF_CONTAINER:?set CACHE_OFF_CONTAINER}"
docker inspect "$CACHE_ON_CONTAINER" > cache-on.inspect.json
docker inspect "$CACHE_OFF_CONTAINER" > cache-off.inspect.json
```

Transfer the three files into `.data/import/` through the maintainer's existing authenticated channel. Do not put a password in shell history, a script, a Git remote, or this repository.

- [ ] **Step 2: Write tests for path normalization and secret rejection**

The fixture inspect JSON must contain `/srv/models/main`, `/srv/models/draft`, `PYTHONPATH=/srv/sglang/python`, and a fake RFC1918 IP. Assert that the importer emits `/models/main`, `/models/draft`, removes the host `PYTHONPATH`, and rejects any remaining private IP, token, `/home/`, or `/Users/` value.

Run: `.venv/bin/pytest tests/test_import_legacy_evidence.py tests/test_scan_public_tree.py -v`

Expected: FAIL because both tools are absent.

- [ ] **Step 3: Implement allowlist-based import**

`tools/import_legacy_evidence.py` must:

- Require exactly one inspected container object per JSON file.
- Read only `.Config.Cmd`, `.Config.Entrypoint`, selected `.Config.Env`, `.HostConfig`, and image identity.
- Replace the detected main and draft host paths with `/models/main` and `/models/draft`.
- Drop `PYTHONPATH`, registry credentials, SSH variables, proxy credentials, hostname, IP, and experiment result paths.
- Assert the cache-on invariants: DFlash block 12, window 8192, FlashInfer target/draft, Radix enabled, memory fraction 0.80, prefill 32768/32768, CUDA Graph 1/2/4, `extra_buffer`.
- Assert the cache-off invariants: DFlash block 12, window 8192, FlashInfer target/draft, Radix disabled, memory fraction 0.75, CUDA Graph 1/2/4, `no_buffer`.
- Emit deterministic `profiles/cache-on/profile.yaml` and `profiles/cache-off/profile.yaml` with sorted environment keys and an ordered argument list.
- Extract the formal benchmark request set into both workload files, preserving prompt bytes, sampling values, concurrency, output length, and timeout; use separate warmup requests, set the SGLang cache-clear endpoint, and prove the measured prompts are identical across profiles.
- Emit `cache-on-hit.yaml` as a supplemental workload with an intentional repeated prefix and no cache clear between its priming request and measured request; its results are reported separately and never enter the three core ±5% comparisons.
- Fail if a required invariant cannot be proven; never synthesize a missing flag.

`tools/scan_public_tree.py` must walk tracked candidate files and fail on private IPv4 ranges, the source username, shell password patterns, common token prefixes, `/home/NAME`, `/Users/NAME`, model weight extensions, files over 10 MiB, and symlinks leaving the repository.

- [ ] **Step 4: Run importer tests, then import the real evidence**

Run: `.venv/bin/pytest tests/test_import_legacy_evidence.py tests/test_scan_public_tree.py -v`

Expected: all tests PASS.

Run:

```bash
.venv/bin/python tools/import_legacy_evidence.py \
  --cache-on-inspect .data/import/cache-on.inspect.json \
  --cache-off-inspect .data/import/cache-off.inspect.json \
  --results-archive .data/import/legacy-results.tar.gz \
  --repository-root .
.venv/bin/python tools/scan_public_tree.py --root .
```

Expected: two profile YAML files, two byte-equivalent core workload files, one cache-hit supplemental workload, and sanitized reference evidence are created; the scan exits 0. If any invariant is missing, stop this task and recapture the formal run rather than editing around the failure.

- [ ] **Step 5: Commit tooling, tests, profiles, and sanitized evidence**

```bash
git add tools tests/test_import_legacy_evidence.py tests/test_scan_public_tree.py profiles benchmark/workloads reference
git commit -m "feat: import and sanitize formal best profiles"
```

### Task 11: Hermetic ARM64 runtime image and Compose profiles

**Files:**
- Create: `container/Dockerfile`
- Create: `container/source-manifest.txt`
- Create: `container/verify_image.py`
- Populate: `container/patches/`
- Populate: `container/sglang-overlay/`
- Populate: `container/triton_kernels/`
- Populate: `container/moe-config/`
- Create: `profiles/cache-on/compose.yaml`
- Create: `profiles/cache-off/compose.yaml`
- Create: `tests/test_container_contract.py`

- [ ] **Step 1: Write container contract tests before importing runtime files**

Test the Dockerfile text and both Compose files for these invariants:

- `FROM` is parameterized by `BASE_IMAGE`, and the build command supplies a `sha256` digest.
- No `latest`, model download command, source-host path, or host `PYTHONPATH` mount exists.
- Compose uses `${IMAGE_REF}`.
- `${MAIN_MODEL_DIR}:/models/main:ro` and `${DRAFT_MODEL_DIR}:/models/draft:ro` are exact mounts.
- `${RUN_DIR}:/results` is the only writable host bind.
- Both services use host networking, GPU access, and their imported ordered server arguments.

Run: `.venv/bin/pytest tests/test_container_contract.py -v`

Expected: FAIL because container and Compose files are absent.

- [ ] **Step 2: Copy only audited runtime inputs from the sanitized import area**

Use the image build audit manifest from Task 10 to copy the exact `matmul_ogs.py`, its verifier, MoE config, and the SGLang patch/override files into the three container subdirectories. For every copied file, record source SHA256 and destination SHA256 in `container/source-manifest.txt`; the two values must match. Do not copy `.git`, caches, logs, models, compiled objects, or host configuration.

- [ ] **Step 3: Add the hermetic Dockerfile and in-image verifier**

```dockerfile
# container/Dockerfile
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG SOURCE_REPOSITORY
ARG SOURCE_COMMIT
ARG SGLANG_COMMIT
ARG RELEASE_VERSION

LABEL org.opencontainers.image.source="${SOURCE_REPOSITORY}" \
      org.opencontainers.image.revision="${SOURCE_COMMIT}" \
      org.opencontainers.image.version="${RELEASE_VERSION}" \
      io.qwen36.sglang.commit="${SGLANG_COMMIT}"

COPY patches/ /opt/qwen36/patches/
COPY sglang-overlay/ /opt/qwen36/sglang-overlay/
COPY triton_kernels/ /opt/qwen36/triton_kernels/
COPY moe-config/ /opt/qwen36/moe-config/
COPY source-manifest.txt /opt/qwen36/source-manifest.txt
COPY verify_image.py /opt/qwen36/verify_image.py

RUN python3 /opt/qwen36/verify_image.py

ENV QWEN36_MOE_CONFIG_DIR=/opt/qwen36/moe-config
ENV PYTHONPATH=/opt/qwen36/sglang-overlay/python
WORKDIR /workspace
ENTRYPOINT ["python3", "-m", "sglang.launch_server"]
```

Adapt the base image in a preceding audited build stage if the current runtime still needs the distro layer. Both stages must use registry digests supplied by the release workflow; a tag-only `BASE_IMAGE` must be rejected before `docker buildx build` runs.

`container/verify_image.py` must import the patched SGLang modules, import the shipped Triton kernel, verify every entry in `container/source-manifest.txt`, and assert that neither `/models/main` nor `/models/draft` exists at build time.

- [ ] **Step 4: Generate Compose files from the imported profile YAML**

Both Compose files use this fixed service contract, with `command` populated from the ordered imported arguments:

```yaml
services:
  server:
    image: ${IMAGE_REF}
    network_mode: host
    gpus: all
    ipc: host
    volumes:
      - ${MAIN_MODEL_DIR}:/models/main:ro
      - ${DRAFT_MODEL_DIR}:/models/draft:ro
      - ${RUN_DIR}:/results
    restart: "no"
```

The cache-off command must contain the explicit Radix-disable option. The cache-on command must not accidentally inherit it. Both commands must use `/models/main` and `/models/draft`, not environment-specific paths.

- [ ] **Step 5: Run contract tests and a local Dockerfile parse**

Run:

```bash
test -n "${PINNED_BASE_IMAGE:?set PINNED_BASE_IMAGE from the audited base digest}"
test "${PINNED_BASE_IMAGE#*@sha256:}" != "$PINNED_BASE_IMAGE"
.venv/bin/pytest tests/test_container_contract.py -v
docker buildx build --check --build-arg BASE_IMAGE="$PINNED_BASE_IMAGE" container
```

Expected: pytest PASS and Docker build check exits 0 against the audited immutable base.

- [ ] **Step 6: Commit the public runtime definition**

```bash
git add container profiles tests/test_container_contract.py
git commit -m "feat: define hermetic GB10 runtime image"
```

### Task 12: Model manifests and release materialization

**Files:**
- Create: `tools/make_model_manifest.py`
- Create: `tools/materialize_release.py`
- Create: `tests/test_make_model_manifest.py`
- Create: `tests/test_materialize_release.py`
- Create after certification: `releases/v1.0.0/release-lock.yaml`
- Create after certification: `releases/v1.0.0/checksums.txt`

- [ ] **Step 1: Write tests for complete file inventories and two-source equality**

Use two tiny fixture directories with identical `config.json` and `model.safetensors`. Assert `make_model_manifest.py` emits sorted relative paths, sizes, and SHA256. Change one byte in the ModelScope fixture and assert materialization fails with the mismatched path.

Run: `.venv/bin/pytest tests/test_make_model_manifest.py tests/test_materialize_release.py -v`

Expected: FAIL because release tools are absent.

- [ ] **Step 2: Implement manifest generation**

`tools/make_model_manifest.py` must:

- Refuse symlinks, sockets, devices, absolute paths, partial files, and files outside the model root.
- Include all runtime-required config, tokenizer, index, and safetensors files.
- Exclude only documentation images and hub cache metadata via an explicit filename allowlist/denylist committed in the tool.
- Hash files in 8 MiB chunks.
- Write deterministic YAML sorted by relative path.
- Support `--compare` and fail if path, size, or SHA256 differs between source snapshots.

- [ ] **Step 3: Prove the local optimized models map to both public hubs**

Extend `make_model_manifest.py` with `--download-source`. It must create a `ModelSpec` from the experiment-host canonical manifest plus an explicitly supplied repository and 40-character revision, then call `download_model`. Download each pinned source revision into separate ignored staging directories, not the final model directory:

```bash
test "${#MAIN_HF_REVISION}" -eq 40
test "${#MAIN_MS_REVISION}" -eq 40
test "${#DRAFT_HF_REVISION}" -eq 40
test "${#DRAFT_MS_REVISION}" -eq 40
.venv/bin/python tools/make_model_manifest.py --download-source huggingface --repo Qwen/Qwen3.6-35B-A3B --revision "$MAIN_HF_REVISION" --model main --destination .data/proof/huggingface
.venv/bin/python tools/make_model_manifest.py --download-source modelscope --repo Qwen/Qwen3.6-35B-A3B --revision "$MAIN_MS_REVISION" --model main --destination .data/proof/modelscope
.venv/bin/python tools/make_model_manifest.py --download-source huggingface --repo z-lab/Qwen3.6-35B-A3B-DFlash --revision "$DRAFT_HF_REVISION" --model draft --destination .data/proof/huggingface
.venv/bin/python tools/make_model_manifest.py --download-source modelscope --repo z-lab/Qwen3.6-35B-A3B-DFlash --revision "$DRAFT_MS_REVISION" --model draft --destination .data/proof/modelscope
```

Run the manifest comparison for main and draft. Compare the resulting manifests with hashes generated from the experiment-host model directories. Expected: all runtime-required files match. A mismatch blocks release; do not select the newest remote revision as a substitute.

- [ ] **Step 4: Implement deterministic release materialization**

`tools/materialize_release.py` accepts the following concrete inputs: release state (`candidate` or `final`), release version, Git commit, built image digest, Cosign identity, base image digest, SGLang commit, two model manifests with two pinned source revisions, imported profiles, workload hashes, hardware fingerprint, and reference raw results. It validates every input, computes the three metric references from raw results with `metrics.evaluate`, and writes `release-lock.yaml` plus `checksums.txt` atomically. Candidate state is allowed only for local certification; final state additionally requires the two-machine result evidence. It refuses tag-only images, non-40-character model revisions, missing signatures, missing license files, `INVALID_RUN`, and private data detected by `scan_public_tree.py`.

- [ ] **Step 5: Run release-tool tests and commit**

Run: `.venv/bin/pytest tests/test_make_model_manifest.py tests/test_materialize_release.py -v`

Expected: all tests PASS.

```bash
git add tools/make_model_manifest.py tools/materialize_release.py tests/test_make_model_manifest.py tests/test_materialize_release.py
git commit -m "feat: materialize immutable releases"
```

### Task 13: Public CI, trusted GB10 release workflow, and supply-chain evidence

**Files:**
- Create: `.github/workflows/ci.yml`
- Create: `.github/workflows/release.yml`
- Create: `tests/test_workflow_policy.py`

- [ ] **Step 1: Write workflow-policy tests**

Parse both workflow YAML files with PyYAML and assert:

- `ci.yml` runs on pull requests using GitHub-hosted ARM64 or Ubuntu runners and has read-only contents permission.
- `release.yml` has only `workflow_dispatch` and protected tag triggers.
- No `pull_request` or `pull_request_target` job can select labels containing `self-hosted` or `gb10`.
- Release permissions are exactly `contents: write`, `packages: write`, `id-token: write`, and `attestations: write` where needed.
- Cosign signing uses GitHub OIDC and no stored signing key.

Run: `.venv/bin/pytest tests/test_workflow_policy.py -v`

Expected: FAIL because workflows are absent.

- [ ] **Step 2: Add CPU-only public CI**

`ci.yml` must check out the immutable commit, set up Python 3.11, install `.[dev]`, run `pytest -q`, run `python -m compileall src tools benchmark`, run the public-tree scanner, and execute `git diff --check`. It must not authenticate to GHCR, mount Docker socket secrets, download models, or touch a self-hosted runner.

- [ ] **Step 3: Add trusted release workflow**

`release.yml` must use the labels `[self-hosted, linux, ARM64, gb10]` and a protected GitHub environment. Its ordered jobs are:

1. Re-run CPU tests and public-tree scan.
2. Build the ARM64 runtime from an immutable base digest.
3. Push `ghcr.io/${{ github.repository_owner }}/qwen36-gb10`.
4. Resolve the pushed digest and sign it with Cosign keyless OIDC.
5. Generate SPDX SBOM and build provenance.
6. Pull the signed digest into a clean runtime namespace.
7. Run cache-on and cache-off three-round benchmarks.
8. Materialize the release lock and checksums.
9. Create the GitHub Release only if both strict results pass.

Set `concurrency` so only one GB10 release job runs at a time. Use `timeout-minutes` on every job. Clean containers, temporary model proof directories, and runner workspace in an `always()` step, but preserve the canonical shared model cache after checksum verification.

- [ ] **Step 4: Run workflow tests and inspect permissions**

Run: `.venv/bin/pytest tests/test_workflow_policy.py -v && .venv/bin/python tools/scan_public_tree.py --root .`

Expected: all tests PASS; scan exits 0.

- [ ] **Step 5: Commit workflows**

```bash
git add .github/workflows tests/test_workflow_policy.py
git commit -m "ci: add safe public and GB10 release workflows"
```

### Task 14: Public documentation, license, and community report template

**Files:**
- Create: `README.md`
- Create: `LICENSE`
- Create: `NOTICE`
- Create: `SECURITY.md`
- Create: `docs/reproduction.md`
- Create: `docs/benchmark-methodology.md`
- Create: `docs/build-from-source.md`
- Create: `docs/troubleshooting.md`
- Create: `docs/licenses.md`
- Create: `.github/ISSUE_TEMPLATE/reproduction.yml`
- Create: `tests/test_docs_contract.py`

- [ ] **Step 1: Write documentation contract tests**

Assert README contains both one-command examples, all three source modes, model/image separation, ARM64/GB10 scope, disk-space calculation, the five statuses, and the two validation levels. Assert every linked local file exists and no internal address, username, password, host path, or mutable image tag appears.

Run: `.venv/bin/pytest tests/test_docs_contract.py -v`

Expected: FAIL because public documentation is absent.

- [ ] **Step 2: Add Apache-2.0 project licensing and third-party notices**

Use the standard Apache License 2.0 text for repository-owned code. `NOTICE` and `docs/licenses.md` must separately list SGLang, the base runtime, Triton-derived files, Qwen main model, and DFlash, including the exact source URL and license file hash from the pinned revisions. Do not assert a license from a mutable model card when the pinned repository license file differs; block release and request legal review in that case.

- [ ] **Step 3: Write task-oriented documentation**

README starts with:

```bash
git clone "$PUBLIC_REPOSITORY_URL"
cd qwen36-gb10-repro
./reproduce.sh cache-on --verify
./reproduce.sh cache-off --verify
```

Define `PUBLIC_REPOSITORY_URL` in the surrounding prose as the HTTPS clone URL displayed by the selected public GitHub repository; do not commit a private remote. Document `--source auto`, explicit ModelScope selection, resume behavior, model directories, digest verification, first-run data volume, expected output tree, and interpretation of statuses.

`docs/benchmark-methodology.md` records the exact frozen formulas from `benchmark/runner/client.py`, three-round median, 3% CV rule, ±5% rule, cold-cache core workload, and cache-hit supplemental workload. `docs/build-from-source.md` states that source-built images must re-run certification and are not assumed equivalent by digest.

- [ ] **Step 4: Add a structured reproduction Issue form**

Require release version, profile, status, exact hardware description, and sanitized attachments `report.md`, `environment.json`, and `summary.json`. Tell users not to attach model weights, secrets, complete server logs before redaction, or private network information.

- [ ] **Step 5: Run documentation and secret scans**

Run:

```bash
.venv/bin/pytest tests/test_docs_contract.py -v
.venv/bin/python tools/scan_public_tree.py --root .
git grep -nE 'latest|192\.168\.|/home/|/Users/|password|ghp_|hf_' -- ':!docs/superpowers/*'
```

Expected: tests and scanner PASS. The grep may match documentation warnings; review each match and confirm none is a credential, mutable runtime reference, internal address, or private path.

- [ ] **Step 6: Commit public documentation**

```bash
git add README.md LICENSE NOTICE SECURITY.md docs .github/ISSUE_TEMPLATE tests/test_docs_contract.py
git commit -m "docs: add public reproduction and support guide"
```

### Task 15: Clean-machine certification and publication handoff

**Files:**
- Create: `releases/v1.0.0/release-lock.yaml`
- Create: `releases/v1.0.0/checksums.txt`
- Create: `releases/v1.0.0/release-notes.md`
- Create: `reference/gb10/cache-on/raw-results.json`
- Create: `reference/gb10/cache-on/summary.json`
- Create: `reference/gb10/cache-off/raw-results.json`
- Create: `reference/gb10/cache-off/summary.json`
- Modify: `STABLE_RELEASE`

- [ ] **Step 1: Run all non-GPU quality gates from a clean worktree**

Run:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q
.venv/bin/python -m compileall -q src tools benchmark
.venv/bin/python tools/scan_public_tree.py --root .
git diff --check
git status --short
```

Expected: tests PASS; compile, scan, and diff checks exit 0; status contains only intentionally uncommitted release artifacts.

- [ ] **Step 2: Build, sign, pull, and verify the release candidate by digest**

First present the clean source commit and intended GHCR repository to the owner. Continue only after the owner supplies the GitHub namespace and explicitly authorizes the candidate image push. Then run the protected release workflow through the image-signing job. Record the resulting GHCR digest, SBOM digest, provenance identifier, base image digest, source commit, and SGLang commit. Pull on the optimization GB10 using the digest only and run the in-image verifier. Use these artifacts plus the original formal reference results to run `materialize_release.py --state candidate`; place the generated candidate lock at `releases/v1.0.0/release-lock.yaml` without committing it yet. Expected: signature and all embedded source hashes verify, and the candidate lock contains no floating reference.

- [ ] **Step 3: Certify both profiles on the optimization GB10**

Start with no running inference containers and a verified canonical model cache. Run:

```bash
./reproduce.sh cache-on --release v1.0.0 --source auto --verify
./reproduce.sh cache-off --release v1.0.0 --source auto --verify
```

Expected: three rounds per profile have CV ≤3%; TTFT, Prefill, and Decode all satisfy ±5% or an all-better run is explicitly marked baseline divergence and audited before accepting a new reference. Save raw results, environment, lock, logs, summary, and report.

- [ ] **Step 4: Prove the ModelScope-only path without reusing Hugging Face hub metadata**

Use a new empty model root and run one profile with `--source modelscope`. Expected: all files verify against the canonical manifest and the server loads both main and draft models. Delete only the proof directory after recording the manifest comparison.

- [ ] **Step 5: Certify on a second clean GB10**

Clone the candidate commit from an authenticated repository URL or a clean Git bundle into a new directory on the second machine, with no copied scripts or local image tags. Execute both strict commands. Expected: both result statuses are `REPRODUCED`; all three metrics for each profile are within ±5%. If only the first machine passes, publish at most `REFERENCE_VALIDATED`, not `REPRODUCED_ON_SECOND_GB10`.

- [ ] **Step 6: Materialize and review the immutable release**

Run `tools/materialize_release.py --state final` with the verified inputs from Steps 2–5, replacing the candidate lock atomically. Then run the complete test and public-tree scan again. Verify that every digest and revision in `release-lock.yaml` resolves, every reference can be recomputed from raw results, and the repository contains no model shard.

- [ ] **Step 7: Commit the certified release**

```bash
git add releases/v1.0.0 reference/gb10 STABLE_RELEASE
git commit -m "release: certify v1.0.0 on GB10"
```

- [ ] **Step 8: Stop for explicit publication authorization**

Before making the source repository public, pushing the final release commit, creating the final tag, or creating the GitHub Release, present the final repository path, commit, candidate image digest, model revisions, secret-scan result, and both-machine performance report to the owner. Proceed with final publication only after explicit authorization. The candidate image authorized in Step 2 remains clearly labeled as a candidate until this gate passes.

## Final verification checklist

- [ ] `git status --short` is clean.
- [ ] `pytest -q` passes on a clean Python 3.11 environment.
- [ ] Public CI never schedules untrusted PR code on the GB10 runner.
- [ ] Dockerfiles and release locks contain no `latest` or tag-only runtime references.
- [ ] Container layers contain no model weights.
- [ ] HF and ModelScope snapshots match the same canonical file manifests.
- [ ] Cache-on and cache-off launch arguments match formal evidence.
- [ ] Cache-off proves Radix Cache is disabled; cache-on supplemental cache-hit test passes.
- [ ] TTFT, Prefill, and Decode are recomputable and within ±5% on the second GB10.
- [ ] SBOM, provenance, signature, checksums, licenses, and public reports are attached to the same immutable release.
- [ ] Secret and private-path scans return zero findings.
