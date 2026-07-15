[English](troubleshooting.md) | [简体中文](../zh-CN/troubleshooting.md)

# Troubleshooting

## Host Checks Fail

Run:

```bash
.venv/bin/qwen36-repro check-host --model-root /path/to/models
```

Replace the example with the model directory that the reproduction will actually use; otherwise the disk check runs against the wrong filesystem. Address each reported architecture, GPU, driver, CUDA, firmware, unified-memory, temperature/thermal-slowdown, NVIDIA toolkit, power-attestation, device-identity, active-GPU-process, or disk issue. Both `aarch64` and `arm64` identify the target architecture. `Memory-Usage: Not Supported` is expected on the DGX Spark unified-memory platform; this project reads `/proc/meminfo`. Set `QWEN36_POWER_SUPPLY_ATTESTED=1` only after confirming use of the NVIDIA-supplied 240W adapter. Do not weaken the release lock merely to obtain a green result; a different environment must retain `COMPATIBILITY_RUN` status.

## Hugging Face Download Times Out

The default mode tries Hugging Face before ModelScope:

```bash
./reproduce.sh cache-on --source auto --verify
```

On networks where Hugging Face remains unreachable, use:

```bash
./reproduce.sh cache-on --source modelscope --verify
```

Files that already passed verification are reused. Incomplete files remain as `.part` and resume when the server supports Range requests. Do not rename or edit shards manually. If a checksum mismatch repeats, delete the affected `.part`, check for a transparent proxy or disk errors, and retry. Stop and report the release and relative file path when neither source matches.

## Insufficient Disk Space

Runtime-required weights total 72,874,798,157 bytes, and strict preflight requires at least 160,000,000,000 bytes free. The model root and `.part` files must be on the same filesystem for atomic rename. Use `--model-root` to select a local filesystem with enough capacity; avoid network filesystems and multiple download processes sharing a directory.

## Cosign or Image Verification Fails

Confirm that Cosign is installed, the system clock is correct, and GHCR and Sigstore services are reachable. The tool checks certificate identity, OIDC issuer, the digest-form image reference, and the RepoDigest after Docker pulls the image. Do not substitute a floating tag or bypass checks with `--insecure-ignore-*`. Treat a signature identity that does not match the release tag as a supply-chain error.

## Service Does Not Become Ready

Initial model loading and kernel compilation can take several minutes; the health check waits up to 15 minutes. Check whether another process occupies the GPU, every model file passed verification, the NVIDIA runtime can expose the device to the container, and the Docker daemon has enough disk space. Never paste the full service log into a public Issue. Search it locally and prepare the smallest useful sanitized excerpt.

## `INVALID_RUN`

`INVALID_RUN` means the three-round CV of at least one core metric exceeded 3%; it is not a confirmed performance regression. Common causes include thermal slowdown, insufficient power, background GPU/CPU/IO workloads, container cold-start differences, and network storage. Keep the machine idle, use the supplied 240W adapter, stabilize cooling, and rerun all three rounds. Do not discard only an unfavorable round.

## `NOT_REPRODUCED`

First confirm that this is not a compatibility environment. Then compare the result directory's release lock, environment, three raw rounds, and reference values. See [Benchmark Methodology](benchmark-methodology.md) for all three metrics. If the environment and hashes match but the run still fails, file a structured reproduction Issue with manually reviewed `environment.json`, `summary.json`, and `report.md` attachments.

## Cache Results Look Unexpected

Core certification uses cold-cache measurements. The `cache-on` cache-hit file is supplemental and does not participate in the ±5% decision; `cache-off` must include the locked argument that disables Radix Cache. Do not compare cache-hit TTFT directly with the cold-cache reference, and do not change the profile during a run.

Public attachments must follow the [Security Policy](../../SECURITY.md): model weights, secrets, full server logs, private network information, and unsanitized absolute paths are forbidden.
