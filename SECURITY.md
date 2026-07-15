[English](SECURITY.md) | [简体中文](SECURITY.zh-CN.md)

# Security Policy

## Supported Scope

Control-plane code, container build files, and signature-verification paths at formal release tags are supported. Unreleased branches, locally modified images, third-party model mirrors, and compatibility environments receive best-effort support only.

## Report Vulnerabilities Privately

Do not use a public Issue to report a potential credential leak, arbitrary code execution, path traversal, signature bypass, or supply-chain substitution. Contact the maintainers privately through a GitHub Security Advisory and include the affected commit/tag, a minimal reproduction, and an impact description. Never attach a real token, model file, or full log containing private information.

After confirmation, maintainers will fix the issue on a private branch, add a regression test, and publish a security advisory when appropriate. Response time depends on maintainer availability; this project provides no commercial SLA.

## Trust Boundary

- Models come from pinned Hugging Face or ModelScope revisions and are verified file-by-file before startup.
- Container images are verified by registry digest and Cosign identity; floating tags are not trusted.
- `--trust-remote-code` is used only with a pinned, hash-verified model directory; a model revision change requires a new release.
- The host Docker daemon, NVIDIA driver/firmware, kernel, and root privileges are within the user's trust boundary.
- Sanitization tooling reduces accidental-disclosure risk but never replaces human review.
- DFlash still lacks an independent license file. Formal publication is gated by `LEGAL_REVIEW_REQUIRED`, and model weights may not enter Git, an image, or a release asset.

Before filing a public reproduction report, follow [Troubleshooting](docs/en/troubleshooting.md) and attach only reviewed, sanitized `environment.json`, `summary.json`, and `report.md` files. Do not upload model weights, full server logs, secrets, private network addresses, or unreviewed environment variables. See the [Third-Party License Inventory](docs/en/licenses.md) for licensing and supply-chain boundaries.
