[English](reproduction.md) | [简体中文](../zh-CN/reproduction.md)

# Complete Reproduction Guide

## 1. Select a Certifiable Release

Strict reproduction must run from a clean checkout of a formal tag. `STABLE_RELEASE` at the repository root identifies the default release. Its corresponding `releases/<version>/release-lock.yaml` must exist and lock the Git commit, fallback source revisions and the locally validated per-file hashes for both models, image digest, Cosign identity, hardware fingerprint, workload, and reference results.

If a release has only `CANDIDATE` status or does not include a local release lock, it is not yet a public one-command reproduction release. See [Acceptance Outcomes](../../README.md#acceptance-outcomes) on the project home page for certification-level definitions.

```bash
git clone https://github.com/Approaching-AI/qwen36-gb10-highspeed.git
cd qwen36-gb10-highspeed
git checkout "$(cat STABLE_RELEASE)"
```

## 2. Check the Host

The target environment is Linux ARM64 with NVIDIA GB10. Install Python 3.11+, Docker Engine, Docker Compose v2, NVIDIA Container Toolkit, and Cosign. Confirm that the current user can run Docker, `nvidia-smi`, and `nvidia-container-cli info`. Strict checks cover architecture, GPU, driver, CUDA compatibility, firmware, unified memory, temperature, thermal slowdown, active GPU processes, and disk space. Because `nvidia-smi` does not report dedicated-memory use on DGX Spark, the memory gate reads `/proc/meminfo`.

Software cannot reliably identify the power adapter connected to a DGX Spark. Manually confirm that the machine uses the NVIDIA-supplied 240W adapter, then make the explicit attestation:

```bash
export QWEN36_POWER_SUPPLY_ATTESTED=1
MODEL_ROOT=.data/models
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/qwen36-repro check-host --model-root "$MODEL_ROOT"
```

`--model-root` makes the disk gate inspect the filesystem that will actually hold the models and `.part` files. The later reproduction must use the same value. A nonzero return means the environment does not match the release lock. Standard `--verify` mode stops before download and startup and leaves a `COMPATIBILITY_RUN` report. You may omit `--verify` to continue for compatibility diagnostics, but that result can still only be labeled `COMPATIBILITY_RUN`.

The report's `device_identity_commitment_sha256` is a one-way commitment computed from a random salt in the release lock and the local `/etc/machine-id`. It does not reveal the original machine ID and cannot be correlated across candidate versions. Certification tooling uses it to prevent two runs on the same machine from being presented as a two-machine result. A release approver must still confirm physical independence manually.

Before a strict test, also:

1. Confirm use of the NVIDIA-supplied 240W power adapter.
2. Stop every other GPU workload.
3. Keep cooling stable and avoid thermal slowdown.
4. Leave at least 160,000,000,000 bytes free on the filesystem containing the model directory.

## 3. Download Models and Run

Model weights always remain on the host. The default root is `.data/models`; use `--model-root` to select another directory on the same filesystem. Multiple concurrent download processes must not write to the same directory.

```bash
./reproduce.sh cache-on --source auto --model-root "$MODEL_ROOT" --verify
./reproduce.sh cache-off --source auto --model-root "$MODEL_ROOT" --verify
```

Source modes:

- `--source auto`: try each locked file from Hugging Face first, then ModelScope.
- `--source huggingface`: use only the locked Hugging Face revision.
- `--source modelscope`: use only the locked ModelScope revision, which is useful on networks where Hugging Face is unreliable.

An existing file whose size and SHA256 match the release manifest is reused without network access. A missing or invalid file is written to a `.part` path in the same directory and resumes from the existing offset when the server supports HTTP Range. It is renamed atomically only after both its size and SHA256 match the release manifest. A source response that differs from the candidate-validated manifest is rejected.

The runner then:

1. Runs a lightweight preflight before download and captures dynamic host state again after the models and image are ready but before service startup.
2. Verifies the Cosign signature using the OIDC issuer and workflow identity from the release lock.
3. Pulls and verifies the container image by immutable digest.
4. Mounts the main-model and DFlash directories read-only at stable container paths.
5. Starts the selected profile and waits for its health check.
6. Flushes cache and runs a fixed warmup before each of three core workload rounds.
7. Runs the supplemental `cache-hit` workload for `cache-on`; supplemental results do not participate in core certification.
8. Stops the container and writes sanitized results.

Do not restart Docker, change the power supply, start another GPU job, or edit workload files during download or benchmarking. Any hash change in a locked file stops the run.

## 4. Review and Re-verify Results

Each run creates an independent directory under `runs` containing:

```text
environment.json
release-lock.yaml
server.log
requests.jsonl
raw-results.json
summary.json
report.md
```

Read `report.md` and `summary.json` first. See [Benchmark Methodology](benchmark-methodology.md) for the core status definitions. You can recompute the decision from the copy of the release lock in the result directory without restarting the service:

```bash
./verify-result.sh runs/<run-id>
```

If the service is already running with the same release and profile, you can repeat only the core workload:

```bash
./benchmark.sh cache-on
./benchmark.sh cache-off
```

`benchmark.sh` does not start the service or recheck the host. Its output is diagnostic and cannot by itself prove end-to-end reproduction.

## 5. Share Evidence

Attach only manually reviewed `environment.json`, `summary.json`, and `report.md` files to a public Issue. The tool removes common user names, private addresses, tokens, and absolute paths, but automated sanitization is not a confidentiality guarantee. Do not upload model files, `.part` files, full service logs, shell history, or environment-variable dumps. See [Troubleshooting](troubleshooting.md) and the [Security Policy](../../SECURITY.md) before asking for help.
