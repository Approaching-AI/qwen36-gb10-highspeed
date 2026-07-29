[English](release-process.md) | [简体中文](../zh-CN/release-process.md)

# Candidate Build and Formal Release Process

This project separates “build and run GPU performance” from “create the formal Git tag” into two trust stages. The formal tag therefore already contains `releases/<version>/release-lock.yaml`, checksums, and all public evidence when it is created. The release workflow cannot build an image first and then generate a lock that does not belong to that tag.

## 1. Protected Environment

Repository administrators must configure two GitHub Environments:

- `gb10-candidate`: approval is restricted to trusted maintainers and execution is bound to a `[self-hosted, linux, ARM64, gb10]` runner; PR code is not accepted.
- `gb10-release`: approves the final GitHub Release on a GitHub-hosted runner with no access to model directories or the GPU runner.

`STABLE_RELEASE` must remain `UNRELEASED` until the first formal version is complete. Do not write `v1.0.0` early, because the home-page one-command flow would point to a nonexistent lock.

## Private Reference-Machine Candidate

Before the formal candidate workflow is available, maintainers may use [Private Reference-Machine Validation](private-validation.md) to validate both profiles on the original optimized machine. This stage must begin from a clean checkout of private-repository `main`, build from the pinned base image with no cache, and recompute SHA256 for every existing host model file. The only valid outcomes are `PRIVATE_REFERENCE_VALIDATED` and `INVALID_RUN`; do not label the result `REFERENCE_VALIDATED`, `REPRODUCED`, or `REPRODUCED_ON_SECOND_GB10`.

Private evidence only freezes first-machine reference performance and exercises the delivery path. It does not include a candidate registry digest, Cosign signature, SBOM, legal approval, or second independent GB10 evidence. After private reference-machine validation, `STABLE_RELEASE` therefore remains `UNRELEASED`, and no formal tag or GitHub Release may be created.

## 2. Generate the Candidate Delivery

Manually run `.github/workflows/candidate.yml` from the protected branch commit that will be built, entering the intended version such as `v1.0.0`. The workflow:

1. Completes inexpensive GB10 preflight before any GHCR login, build, or signing and requires explicit human attestations for power and an independent physical machine.
2. Builds an ARM64 image from the pinned base image and uses only its digest afterward.
3. Uses the candidate workflow's GitHub OIDC identity for Cosign signing and build provenance.
4. Generates an SPDX SBOM and uses Grype to block High/Critical vulnerabilities.
5. Computes a per-file size and SHA256 manifest for the fixed main-model and DFlash directories already on the runner, uses those exact files for inference, and recomputes the manifests after benchmarking. The lock retains pinned Hugging Face and ModelScope revisions as download locations, but candidate validation does not redownload unchanged weights.
6. Recaptures temperature, available unified memory, thermal slowdown, GPU use, and toolchain state before each profile, then runs `cache-on`, `cache-on-hit`, and `cache-off`.
7. Writes a recomputable certification record for the first machine and runs `materialize_release.py --state candidate`.
8. Packs `.data/release/...` and `.data/candidate/<version>/...` unchanged into one `tar.gz`, then uploads the candidate handoff artifact. Tar preserves the top-level hidden `.data` directory; normalization by the GitHub artifact's outer ZIP does not alter the layout inside the tar archive.

The candidate image tag is for discovery only; certification always binds the registry digest. A candidate handoff is not a formal GitHub Release and cannot be labeled `REPRODUCED_ON_SECOND_GB10`.

## 3. Reproduce on a Second GB10

On a second independent GB10 of the same specification, make a clean checkout of the `provenance.git_commit` recorded in the candidate lock. Download and expand the outer ZIP from the GitHub artifact, place its only candidate `tar.gz` at the repository root, and run:

```bash
VERSION=v1.0.0
HANDOFF="qwen36-${VERSION}-<github-run-id>-candidate.tar.gz"
tar -xzf "$HANDOFF"
test -f ".data/candidate/$VERSION/release-lock.yaml"
mkdir -p "releases/$VERSION"
cp ".data/candidate/$VERSION/release-lock.yaml" \
  "releases/$VERSION/release-lock.yaml"
export QWEN36_POWER_SUPPLY_ATTESTED=1  # Confirm the second machine uses the NVIDIA-supplied 240W adapter
./reproduce.sh cache-on --release "$VERSION" --source auto --verify
./reproduce.sh cache-off --release "$VERSION" --source auto --verify
```

Both runs must return `REPRODUCED`. Use `machine-1.json` from the candidate artifact as the public schema for the second-machine evidence: assign a different non-sensitive `machine_id`, bind the same release, image digest, profile/Compose/workload SHA256 values, and reference both runs' `raw-results.json` and `environment.json`. The second evidence file's `hardware_fingerprint_sha256` must use the measured value from that machine's environment report. The two machines may have their own hardware fingerprints as long as both satisfy the same locked constraints and at least one matches the candidate reference fingerprint.

When the second machine already contains files matching the release manifest, `reproduce.sh` verifies and reuses them without downloading model weights.

Also copy `device_identity_commitment_sha256` from the environment report, and set `independent_physical_machine_attested: true` only after a human confirms this is another independent physical GB10. The candidate's random salt prevents direct correlation of commitments across candidate versions, and raw machine-id is never public. Different commitments prove only different Linux machine identities; physical independence remains an explicit human trust gate, not TPM remote attestation. Do not copy the first machine's raw results or commitment. The materializer rejects an identical device identity, identical raw-result hash, or missing human attestation, and recomputes all three metrics and the complete HostReport (`strict_ok`, empty `issues`, Linux/ARM64, exact GB10 model, driver, CUDA, firmware, Docker architecture, unified memory, temperature/thermal slowdown, power attestation, disk, and the hardware fingerprint recomputed from measured fields).

## 4. Materialize the Final Directory

An authorized reviewer must first complete `reference/legal/dflash-review.yaml`; see the [Third-Party License Inventory](licenses.md) for its structure and constraints. The approval must cover both DFlash revisions in the lock, permit only upstream download, and retain `redistribution_allowed: false`.

In a successor commit to the candidate source commit, copy the candidate `request.yaml` to a final request and make only these three classes of changes:

- `state: final`;
- `legal_review: reference/legal/dflash-review.yaml`;
- `certification_evidence` lists evidence for both the first and second machines.

Keep the candidate image digest, Cosign identity, `git_commit`, model revisions, profiles, and raw reference results unchanged, then run:

```bash
python tools/materialize_release.py \
  --request .data/final-request.yaml \
  --repository-root . \
  --output-dir "releases/$VERSION"
```

The tool atomically creates the formal directory, copies the signature bundle, SBOM, provenance, vulnerability report, model manifests, reference raw results, hardware records, legal approval, and two-machine evidence into `releases/<version>/evidence/`, and makes every `checksums.txt` path verifiable from the repository root. Then add `releases/<version>/release-notes.md`, change `STABLE_RELEASE` to the version, run the full test suite, actionlint, public-tree scan, and checksum verification, and commit those files.

## 5. Create the Tag and Publish

The formal tag must point to a commit that already contains the final lock. Push that commit and create the same-name tag only with explicit owner authorization. The tag triggers `.github/workflows/release.yml`, which verifies:

- the final lock agrees with the tag and `STABLE_RELEASE`;
- the build source commit is an ancestor of the tag and only the release, public certification, legal approval, and stable-version pointer were added between them;
- all checksums, control-plane integrity, two-machine evidence, Cosign identity, and GitHub build provenance are valid;
- the image remains the exact digest signed during the candidate stage.

`release.yml` publishes without rebuilding the image, downloading models, running benchmarks, or rematerializing the lock at the tag. After all gates pass, it only attaches the committed lock, checksums, release notes, and `evidence/*` to the GitHub Release.
