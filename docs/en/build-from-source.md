[English](build-from-source.md) | [简体中文](../zh-CN/build-from-source.md)

# Build the Runtime from Source

The formal ±5% baseline is bound by default to the signed ARM64 image digest in the release lock. The public Dockerfile, patches, and tuning files support transparent auditing and derivative builds; they do not imply that any local rebuild will produce the same image digest or inherit official certification automatically.

## Pinned Inputs

- Base image: `docker.io/lmsysorg/sglang@sha256:f9860e7a07845585ccf082ec97bba712086bf10ef9ddaa317085a4a0316a4b8e`.
- SGLang source identity: `5a15cde858ea09b77116212a39356f2fc51b8584`.
- Triton Kernels upstream: Triton `v3.6.0`, with a visible repository patch.
- Vendored `distro 1.9.0` wheel for offline installation.
- Complete file hashes: [source-manifest.txt](../../container/source-manifest.txt).

Build content is defined by [container/Dockerfile](../../container/Dockerfile). SGLang changes are recorded in [sglang-overlay.patch](../../container/patches/sglang-overlay.patch), and Triton changes in [triton-matmul-ogs.patch](../../container/patches/triton-matmul-ogs.patch). The Dockerfile runs in-image checks before and after applying the overlay. Security updates are fetched from PyPI and exact Ubuntu package URLs; package versions and SHA-256 values are locked, and the build fails if downloaded content does not match.

## Example

Build from a clean tag on Linux ARM64/GB10:

```bash
SOURCE_COMMIT="$(git rev-parse HEAD)"
docker buildx build \
  --platform linux/arm64 \
  --no-cache \
  --load \
  --build-arg SOURCE_REPOSITORY="$PUBLIC_REPOSITORY_URL" \
  --build-arg SOURCE_COMMIT="$SOURCE_COMMIT" \
  --build-arg SGLANG_COMMIT=5a15cde858ea09b77116212a39356f2fc51b8584 \
  --build-arg RELEASE_VERSION=local-source-build \
  -t qwen36-gb10:local-source-build \
  container
docker run --rm --entrypoint python3 qwen36-gb10:local-source-build \
  /opt/qwen36/verify_image.py postinstall
```

Docker must be able to obtain the base image by its pinned digest and reach PyPI plus the exact `ports.ubuntu.com` package URLs during the build. Network availability is not guaranteed by this repository, but downloaded security-update content is accepted only when it matches the committed version and SHA-256 locks. The build does not put the main-model or DFlash weights into the image.

Record the local image content digest, builder version, Git commit, base-image digest, and self-check output. If the image exists only under a local tag, use `docker image inspect` to record its image ID. A formal release must push it and refer to its registry digest.

## Certification Boundary

A source build whose digest differs from the official digest must be recertified: run three cold-cache rounds for each of `cache-on` and `cache-off` in the strict GB10 environment, meet the CV and ±5% rules, and write the new digest, SBOM, signature, provenance, and two-machine evidence into a new release lock.

A passing local self-check proves only that expected files and imports are present; it does not prove equivalent performance. Changing the base image, patches, Python packages, compiler, driver, environment variables, or startup arguments also requires recertification. The previous release's `REPRODUCED_ON_SECOND_GB10` status cannot be reused.

See the [License Inventory](licenses.md) for third-party sources, licenses, and exact hashes.
