[English](licenses.md) | [简体中文](../zh-CN/licenses.md)

# Third-Party Sources and License Inventory

This document records pinned sources and evidence for the first public reproduction release. It is not legal advice. The repository-root [LICENSE](../../LICENSE) covers only this project's original control-plane code, documentation, profiles, patches, and configuration. Models, the base image, and third-party code remain subject to their own terms. A formal release must also include an SPDX SBOM enumerating transitive dependencies in the base image.

## SGLang

- Component: the customized SGLang runtime and the public repository overlay.
- Pinned source identity: `5a15cde858ea09b77116212a39356f2fc51b8584`.
- Source: <https://github.com/sgl-project/sglang/commit/5a15cde858ea09b77116212a39356f2fc51b8584>.
- License evidence: <https://raw.githubusercontent.com/sgl-project/sglang/5a15cde858ea09b77116212a39356f2fc51b8584/LICENSE>.
- License: Apache License 2.0.
- Pinned LICENSE SHA256: `1495e1e757ef4d0925a2350563cf5754bb23c51701a8ec4fb3c5cdcbedae6747`.
- Local difference: [sglang-overlay.patch](../../container/patches/sglang-overlay.patch), SHA256 `b379e44e67fc277e3b209aad9a40f34ee6e1c12253ca6727069ffd346c5a683e`.

## Pinned Base Runtime Image

- Component: the `docker.io/lmsysorg/sglang` ARM64 runtime.
- Pinned digest: `sha256:f9860e7a07845585ccf082ec97bba712086bf10ef9ddaa317085a4a0316a4b8e`.
- Source: <https://hub.docker.com/r/lmsysorg/sglang>.
- Inherited SGLang code is Apache-2.0; CUDA, system packages, Python wheels, and other content follow their respective licenses or terms of use.
- Constraint: a formal image must include an SPDX SBOM and build provenance. The SBOM is the itemized inventory of transitive base-image components; this page does not replace it.

## Triton Kernels

- Component: `python/triton_kernels` from Triton `v3.6.0`, including this project's explicit changes to `matmul_ogs.py`.
- Upstream tag commit: `7c56a5e40f7fd928dfd5c72902d5def0097db73a`.
- Upstream file: <https://raw.githubusercontent.com/triton-lang/triton/v3.6.0/python/triton_kernels/triton_kernels/matmul_ogs.py>, SHA256 `d7bd30cb5a1092dcf783b23c7abde88914acb29f6489c9b8f25fcb6243ea3e58`.
- License evidence: <https://raw.githubusercontent.com/triton-lang/triton/v3.6.0/LICENSE>, MIT, SHA256 `92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946`.
- Modified file: [matmul_ogs.py](../../container/triton_kernels/matmul_ogs.py), SHA256 `382167ec96c1d47cdacbe3b5d3bfc227ce6fd1be2beca4f2840c92d69d9172b5`.
- Auditable difference: [triton-matmul-ogs.patch](../../container/patches/triton-matmul-ogs.patch), SHA256 `8a8f1788e734e7af216bebaaa1e327c9efd2ad0e66618ad86e0978ca98e463af`.

The modified file is a derivative of upstream MIT-licensed code. Redistributors must retain the upstream copyright and license notice.

## Qwen3.6-35B-A3B

- Component: main-model weights and runtime-required configuration; model weights do not enter Git or the image.
- Hugging Face: <https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/995ad96eacd98c81ed38be0c5b274b04031597b0>, revision `995ad96eacd98c81ed38be0c5b274b04031597b0`.
- ModelScope: <https://modelscope.cn/models/Qwen/Qwen3.6-35B-A3B/files>, revision `a005c49d476ed5a283c9ec0d2a6b524723f4d925`.
- License evidence: `LICENSE` at the pinned Hugging Face revision, Apache License 2.0, SHA256 `50cbab8a892c5f2993b8c7351a99182507472def3b1374558308605d99b86b32`.
- Integrity: the formal release manifest records path, size, and SHA256 for all 36 runtime-required files from the fixed-version model used in candidate inference; the main model totals 71,926,788,304 bytes. Pinned upstream revisions are download locations, and downloaded files are accepted only when they match this manifest.

Users download from upstream and are responsible for accepting and complying with the model terms. This project does not redistribute model files.

## Qwen3.6-35B-A3B-DFlash

- Component: DFlash draft-model weights and configuration; model weights do not enter Git or the image.
- Hugging Face: <https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash/tree/42d3b34d588423cdae7ba8f53a8cf7789346a719>, revision `42d3b34d588423cdae7ba8f53a8cf7789346a719`.
- ModelScope: <https://modelscope.cn/models/z-lab/Qwen3.6-35B-A3B-DFlash/files>, revision `7606824016476fcf1032f7c47f1e8f8882d71b27`.
- Model-card evidence: the `README.md` front matter at the pinned Hugging Face revision declares `license: mit`, SHA256 `d7356a01881d84e2986e8c127d4ffc85ca9a03504e9c170e73258a409e89796a`.
- Integrity: the formal release manifest records path, size, and SHA256 for all 3 runtime-required files from the fixed-version model used in candidate inference; DFlash totals 948,009,853 bytes. Pinned upstream revisions are download locations, and downloaded files are accepted only when they match this manifest.

`LEGAL_REVIEW_REQUIRED`: neither pinned tree contains a standalone `LICENSE` file. Model-card license metadata may not adequately establish weight provenance, the authorizing party, or redistribution obligations. A formal `final` release and any redistribution of DFlash weights must therefore remain blocked until an auditable legal-review record confirms the applicable terms. The current design only lets users download directly from upstream and does not put DFlash weights in Git, an image, or a release asset. That design does not replace the user's own compliance assessment.

The formal legal gate requires a genuine, publicly auditable approval record at `reference/legal/dflash-review.yaml`. The repository will not prepopulate or fabricate this approval. It must remain absent until a reviewer with authority completes the review; technical candidate validation may continue. The record must have this structure and match both revisions in the release lock exactly:

```yaml
schema_version: 1
component: Qwen3.6-35B-A3B-DFlash
source_revisions:
  huggingface: 42d3b34d588423cdae7ba8f53a8cf7789346a719
  modelscope: 7606824016476fcf1032f7c47f1e8f8882d71b27
decision: approved-upstream-download-only
redistribution_allowed: false
reviewed_at: YYYY-MM-DD
reviewer: reviewer name, team, or traceable role
```

`approved-upstream-download-only` means only that this project may direct users to download the two pinned upstream revisions. `redistribution_allowed: false` still forbids placing DFlash weights in Git, a container image, or a release asset. The materializer validates the structure, revisions, and decision and records the approval file's SHA256 in the release lock.

Both candidate and final releases must include an SPDX JSON SBOM, GitHub build provenance, and a Grype JSON vulnerability report. Their paths and SHA256 values are written to the same release lock. A High/Critical finding blocks publication in both the workflow and materializer.

## distro 1.9.0

- Component: the pure-Python `distro 1.9.0` wheel installed offline in the image.
- Source: <https://pypi.org/project/distro/1.9.0/>; upstream <https://github.com/python-distro/distro>.
- Vendored wheel: [distro-1.9.0-py3-none-any.whl](../../container/vendor/distro-1.9.0-py3-none-any.whl), SHA256 `7bffd925d65168f85027d8da9af6bddab658135b840670a223589bc0c8ef02b2`.
- License: Apache License 2.0; `distro-1.9.0.dist-info/LICENSE` in the wheel has SHA256 `cb5e8e7e5f4a3988e1063c142c60dc2df75605f4c46515e776e3aca6df976e14`.

## Repository Dependencies

The control plane also pins PyYAML 6.0.3 and uses pytest 9.1.1 for tests. They are not copied into the runtime image overlay; Python package management obtains them when this project is installed, and each remains subject to its own license. The release SBOM is authoritative for exact runtime dependencies.
