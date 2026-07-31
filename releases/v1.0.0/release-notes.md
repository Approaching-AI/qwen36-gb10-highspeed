# Qwen3.6-35B-A3B on NVIDIA GB10 — v1.0.0

This is the first formally certified release of the full-BF16
Qwen3.6-35B-A3B inference stack for NVIDIA GB10 and DGX Spark. It combines a
tuned SGLang runtime, Qwen3.6-35B-A3B-DFlash speculative decoding, FlashInfer,
an immutable signed container, and reproducible benchmark evidence from two
independent GB10 systems.

## Reference performance

| Profile | Cache semantics | TTFT | Prefill | Decode |
| --- | --- | ---: | ---: | ---: |
| `cache-on` | cold-cache core workload | 24.92 s | 4,244 tok/s | 70.9 tok/s |
| `cache-on-hit` | primed-prefix supplemental workload | 7.94 s | 8,257 tok/s | 69.9 tok/s |
| `cache-off` | uncached cold requests | 24.98 s | 4,226 tok/s | 71.1 tok/s |

Both core profiles were independently reproduced on the second GB10 within the
locked ±5% acceptance window, with no thermal-slowdown flag and with distinct
device identity commitments.

## Reproduce it

```bash
git clone --branch v1.0.0 \
  https://github.com/Approaching-AI/qwen36-gb10-highspeed.git
cd qwen36-gb10-highspeed
export QWEN36_POWER_SUPPLY_ATTESTED=1
./reproduce.sh cache-on --verify
./reproduce.sh cache-off --verify
```

Existing model files are verified and reused. The workflow downloads only
missing or mismatched files from the pinned Hugging Face or ModelScope
revisions.

## Immutable runtime

```text
ghcr.io/approaching-ai/qwen36-gb10@sha256:d4e9505469af37e7c65b83a8e9a6b3025173ab9836366443eacee2dbf0493ae7
```

The release lock binds that digest to its GitHub OIDC Cosign identity, build
provenance, SPDX SBOM, vulnerability report, model manifests, workload and
profile hashes, raw benchmark rounds, strict environment reports, and
two-machine certification evidence.

## Model and license boundary

Model weights are not included in Git, the container, or the Release assets.
Qwen3.6-35B-A3B-DFlash is approved only for direct download from the two pinned
upstream revisions; redistribution remains prohibited. See the committed
DFlash review and third-party license inventory before use.

For the complete machine-readable contract, start with
[`release-lock.yaml`](release-lock.yaml) and verify every entry in
[`checksums.txt`](checksums.txt).
