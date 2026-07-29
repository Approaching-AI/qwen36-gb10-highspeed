[English](private-validation.md) | [简体中文](../zh-CN/private-validation.md)

# Private Reference-Machine Validation

Before public release, this procedure validates the optimized `cache-on` and `cache-off` configurations on the original GB10 from a clean checkout of the private repository. A successful run receives `PRIVATE_REFERENCE_VALIDATED` status. It establishes only a candidate baseline on the first reference machine; it does not equal a formal public release and does not prove that anyone else can reproduce the result on equivalent hardware.

`STABLE_RELEASE` must remain `UNRELEASED` until the DFlash legal review, a locally verified per-file model manifest, image signing and supply-chain materials, and validation on a second independent GB10 are all complete.

## 1. Security Boundary

Private validation must satisfy every condition below:

1. Run from the `main` branch of `Approaching-AI/qwen36-gb10-highspeed` with no uncommitted files. `origin` must be the SSH or HTTPS address of that repository.
2. Reuse only the main-model and DFlash model directories already on the host. Do not reuse old project source, an old virtual environment, or an old container image.
3. Build from the pinned base image with `--pull --no-cache` and record the local image ID. A private image ID is not a publicly pullable registry digest.
4. Recompute SHA256 for every main-model and DFlash file before and after the image build. Stop validation if any file changes.
5. For `cache-on`, run three cold-cache core workload rounds followed by three supplemental cache-hit rounds. For `cache-off`, run three cold-cache core rounds. Every metric for both profiles must have CV no greater than 3%.
6. Manually confirm use of the NVIDIA-supplied 240W power adapter before setting the power attestation. Never make a false attestation to pass the gate.

Models never enter Git, an artifact, or the image. The formal public candidate recomputes the complete manifest for the existing fixed-version model directories before inference and again after benchmarking. Pinned Hugging Face and ModelScope revisions remain fallback download locations for users, but unchanged weights are not downloaded again merely to validate the inference engine.

## 2. Run Both Profiles

Create a clean environment at the private repository root and identify the host model root. That root must contain the `Qwen3.6-35B-A3B` and `Qwen3.6-35B-A3B-DFlash` subdirectories:

```bash
git clone git@github.com:Approaching-AI/qwen36-gb10-highspeed.git
cd qwen36-gb10-highspeed
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"

export QWEN36_POWER_SUPPLY_ATTESTED=1  # Set only after manually confirming the supplied 240W adapter
./validate-private.sh \
  --model-root /path/to/models \
  --profiles all
```

`validate-private.sh` checks repository identity, creates model manifests, runs the pinned-environment preflight, builds a completely fresh local image, verifies live server state, and executes the benchmark in sequence. It removes every container it started whether validation succeeds or fails. Results go to untracked `private-runs/` by default; use `--runs-root` to select another local directory.

Never put an SSH password, token, user name, private address, or real machine identifier in a command, log, or document. Do not run another GPU workload or modify model files during validation.

## 3. Verify the Candidate Result

A successful directory contains at least `candidate.json`, two model manifests, and the environment, server state, three raw rounds, and summary for each profile. Both profiles in `candidate.json` must have `PRIVATE_REFERENCE_VALIDATED` status. An unstable result has `INVALID_RUN` status and cannot become a reference value.

No formal signed baseline exists at this stage, so the process never compares a new result with itself to fabricate `REPRODUCED`. The first machine's three-round medians become an auditable private reference candidate. The actual public reproduction decision requires a formal release lock and a second machine.

## 4. Materialize Sanitized Evidence for Commit

Do not copy the entire run directory. Use only the allowlist materializer to create a new destination that does not already exist:

```bash
CANDIDATE_DIR="$(readlink private-runs/LATEST)"
CANDIDATE_ID="$(basename "$CANDIDATE_DIR")"
python tools/materialize_private_validation.py \
  --run "$CANDIDATE_DIR" \
  --output "validation/private-reference/$CANDIDATE_ID"
python tools/scan_public_tree.py --root validation/private-reference
```

The materializer recomputes three-round statistics, verifies that both runs carry the same device-identity commitment, checks model-manifest bindings, copies only allowed JSON/YAML, and sanitizes and scans again. The output may not contain model weights, image layers, full service logs, private paths, private addresses, user names, credentials, or raw machine IDs. A human must still read every file before commit.

## 5. Move from Private Candidate to Public Release

After private evidence passes, the formal candidate process must still:

1. Recompute and lock the complete manifest of the protected runner's existing fixed-version models, then prove the files remain unchanged across inference benchmarking.
2. Build and lock the image by registry digest, then generate a Cosign signature, provenance, SBOM, and vulnerability report.
3. Complete the legal review for DFlash download and delivery boundaries.
4. Reproduce both profiles from a clean environment on a second independent GB10 of the same specification, using distinct device-identity commitments and a human attestation to pass the two-machine gate.
5. Materialize the final release, update `STABLE_RELEASE`, and only then create the formal tag and GitHub Release.

See [Candidate Build and Formal Release Process](release-process.md) for the complete gate. Until every condition passes, the repository remains private/`UNRELEASED` and must not be promoted as a formal one-command community reproduction release.
