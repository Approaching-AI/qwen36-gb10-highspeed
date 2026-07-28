from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

import yaml


TOPIC_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,49}$")

MANIFEST_FIELDS = {
    "schema_version",
    "state",
    "release",
    "model",
    "draft_model",
    "precision",
    "description",
    "topics",
    "reference",
    "social_preview",
}
MEDIAN_FIELDS = ("decode_tps", "prefill_tps", "ttft_ms")
CANONICAL_DESCRIPTION = (
    "Reproducible full-BF16 Qwen3.6-35B-A3B inference on NVIDIA GB10 / "
    "DGX Spark, powered by tuned SGLang and DFlash."
)
CANONICAL_TOPICS = [
    "qwen3-6",
    "qwen",
    "dgx-spark",
    "nvidia-gb10",
    "sglang",
    "speculative-decoding",
    "dflash",
    "local-llm",
    "llm-inference",
    "reproducible-benchmark",
    "arm64",
    "benchmark",
]
SOCIAL_PREVIEW_SIZE = (1280, 640)
REFERENCE_PERFORMANCE_PROFILES = (
    ("cache-on", "cache_on", "cold-cache core workload"),
    ("cache-on-hit", "cache_on_hit", "primed-prefix supplemental workload"),
    ("cache-off", "cache_off", "uncached cold requests"),
)
RELEASED_README_PROFILES = {
    "README.md": (
        "cold-cache core workload",
        "primed-prefix supplemental workload",
        "uncached cold requests",
    ),
    "README.zh-CN.md": (
        "冷缓存核心 workload",
        "已预热前缀补充 workload",
        "无缓存冷请求",
    ),
}


def _png_size(path: Path) -> tuple[int, int]:
    try:
        header = path.read_bytes()[:24]
    except OSError as exc:
        raise ValueError("social preview is not a PNG") from exc
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError("social preview is not a PNG")
    try:
        return struct.unpack(">II", header[16:24])
    except struct.error as exc:
        raise ValueError("social preview is not a PNG") from exc


def _png_text_metadata(path: Path) -> dict[str, str]:
    try:
        png = path.read_bytes()
    except OSError:
        return {}
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        return {}

    metadata: dict[str, str] = {}
    offset = 8
    while offset + 12 <= len(png):
        length = struct.unpack(">I", png[offset : offset + 4])[0]
        chunk_type = png[offset + 4 : offset + 8]
        chunk_end = offset + 12 + length
        if chunk_end > len(png):
            return {}
        data = png[offset + 8 : offset + 8 + length]
        if chunk_type == b"tEXt" and b"\0" in data:
            keyword, value = data.split(b"\0", 1)
            try:
                metadata[keyword.decode("latin-1")] = value.decode("latin-1")
            except UnicodeDecodeError:
                return {}
        offset = chunk_end
        if chunk_type == b"IEND":
            return metadata
    return {}


def _profile_medians(candidate: object, profile: str) -> object:
    if not isinstance(candidate, dict):
        return None
    profiles = candidate.get("profiles")
    if not isinstance(profiles, list):
        return None
    for item in profiles:
        if not isinstance(item, dict) or item.get("profile") != profile:
            continue
        evaluation = item.get("evaluation")
        if isinstance(evaluation, dict):
            return evaluation.get("medians")
    return None


def _cache_on_hit_medians(candidate: object) -> object:
    if not isinstance(candidate, dict):
        return None
    profiles = candidate.get("profiles")
    if not isinstance(profiles, list):
        return None
    for item in profiles:
        if not isinstance(item, dict) or item.get("profile") != "cache-on":
            continue
        evaluation = item.get("supplemental_evaluation")
        if isinstance(evaluation, dict):
            return evaluation.get("medians")
    return None


def _matches_medians(marketing: object, evidence: object) -> bool:
    return (
        isinstance(marketing, dict)
        and isinstance(evidence, dict)
        and all(marketing.get(name) == evidence.get(name) for name in MEDIAN_FIELDS)
    )


def _reference_performance_row(
    profile: str, cache_semantics: str, medians: object
) -> str | None:
    if not isinstance(medians, dict):
        return None
    try:
        ttft_s = float(medians["ttft_ms"]) / 1000
        prefill_tps = float(medians["prefill_tps"])
        decode_tps = float(medians["decode_tps"])
    except (KeyError, TypeError, ValueError):
        return None
    return (
        f"| `{profile}` | {cache_semantics} | {ttft_s:.2f} s | "
        f"{prefill_tps:,.0f} tok/s | **{decode_tps:.1f} tok/s** |"
    )


def _reference_evidence_links(candidate: object) -> tuple[str, ...] | None:
    if not isinstance(candidate, str) or not candidate:
        return None
    candidate_dir = Path(candidate).parent
    return (
        f"[candidate summary]({(candidate_dir / 'report.md').as_posix()})",
        f"]({(candidate_dir / 'cache-on/raw-results.json').as_posix()})",
        f"]({(candidate_dir / 'cache-on/cache-hit-raw.json').as_posix()})",
        f"]({(candidate_dir / 'cache-off/raw-results.json').as_posix()})",
    )


def _read_public_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None


def _svg_is_canonical(path: Path) -> bool:
    svg = _read_public_text(path)
    if svg is None:
        return False
    return (
        re.search(r'''\bwidth\s*=\s*["']1280["']''', svg) is not None
        and re.search(r'''\bheight\s*=\s*["']640["']''', svg) is not None
        and "Qwen3.6-35B-A3B" in svg
    )


def _safe_repository_path(root: Path, value: object) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        return None
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        return None
    try:
        resolved = (root / path).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    try:
        resolved.relative_to(root)
    except ValueError:
        return None
    return resolved


def _released_reference_violations(root: Path, manifest: dict[str, object]) -> list[str]:
    violations: list[str] = []
    stable_text = _read_public_text(root / "STABLE_RELEASE")
    stable = stable_text.strip() if stable_text is not None else ""
    if not stable or manifest["release"] != stable:
        violations.append("released marketing must match STABLE_RELEASE")

    raw_reference = manifest["reference"]
    reference = raw_reference if isinstance(raw_reference, dict) else {}
    if reference.get("certification_level") != "REPRODUCED_ON_SECOND_GB10":
        violations.append("released marketing certification is not two-machine reproduced")
    if set(reference) != {
        "certification_level",
        "release_lock",
        "cache_on",
        "cache_on_hit",
        "cache_off",
    }:
        violations.append("released marketing reference fields are not canonical")

    lock_path = _safe_repository_path(root, reference.get("release_lock"))
    if lock_path is None:
        violations.append("reference release lock path must be repository-relative")
        return violations
    if reference.get("release_lock") != f"releases/{stable}/release-lock.yaml":
        violations.append("reference release lock must match STABLE_RELEASE")
        return violations
    if not lock_path.is_file():
        violations.append("reference release lock is missing")
        return violations
    lock_text = _read_public_text(lock_path)
    try:
        raw_lock = yaml.safe_load(lock_text) if lock_text is not None else None
    except yaml.YAMLError:
        raw_lock = None
    if not isinstance(raw_lock, dict):
        violations.append("released marketing requires a two-machine final lock")
        return violations
    if raw_lock.get("release") != stable:
        violations.append(
            "reference release lock release must match STABLE_RELEASE"
        )

    provenance = raw_lock.get("provenance")
    certification = provenance.get("certification") if isinstance(provenance, dict) else None
    if (
        raw_lock.get("release_state") != "final"
        or not isinstance(certification, list)
        or len(certification) < 2
    ):
        violations.append("released marketing requires a two-machine final lock")

    profiles = raw_lock.get("profiles")
    profiles = profiles if isinstance(profiles, dict) else {}
    for profile, key in (("cache-on", "cache_on"), ("cache-off", "cache_off")):
        locked_profile = profiles.get(profile)
        locked_reference = (
            locked_profile.get("reference")
            if isinstance(locked_profile, dict)
            else None
        )
        if locked_reference != reference.get(key):
            violations.append(
                f"{profile} final release reference differs from marketing"
            )

    cache_on = profiles.get("cache-on")
    supplemental_result = (
        cache_on.get("supplemental_result") if isinstance(cache_on, dict) else None
    )
    if supplemental_result != reference.get("cache_on_hit"):
        violations.append(
            "cache-on-hit final release reference differs from marketing"
        )
    return violations


def _released_title(decode_tps: object, chinese: bool) -> str | None:
    try:
        value = float(decode_tps)
    except (TypeError, ValueError):
        return None
    rounded = round(value, 1)
    speed = "74+" if rounded >= 74.0 else f"{rounded:.1f}"
    if chinese:
        return f"# 单台 NVIDIA GB10 以 {speed} tok/s 运行 Qwen3.6-35B-A3B"
    return f"# Qwen3.6-35B-A3B at {speed} tok/s on a single NVIDIA GB10"


def _released_readme_violations(root: Path, reference: dict[str, object]) -> list[str]:
    violations: list[str] = []
    lock = reference.get("release_lock")
    for readme, semantics in RELEASED_README_PROFILES.items():
        text = _read_public_text(root / readme)
        chinese = readme == "README.zh-CN.md"
        title = _released_title(
            (reference.get("cache_on") or {}).get("decode_tps")
            if isinstance(reference.get("cache_on"), dict)
            else None,
            chinese,
        )
        expected = [
            title,
            "REPRODUCED_ON_SECOND_GB10",
            f"]({lock})",
        ]
        if chinese:
            expected.extend(
                (
                    "已在两台独立 NVIDIA GB10 上完成复现。",
                    "证据，而非截图",
                )
            )
        else:
            expected.extend(
                (
                    "Reproduced on two independent NVIDIA GB10 systems.",
                    "Evidence, not screenshots",
                )
            )
        for profile, key, cache_semantics in zip(
            ("cache-on", "cache-on-hit", "cache-off"),
            ("cache_on", "cache_on_hit", "cache_off"),
            semantics,
            strict=True,
        ):
            expected.append(
                _reference_performance_row(
                    profile, cache_semantics, reference.get(key)
                )
            )
        stale = (
            "UNRELEASED",
            "PRIVATE_REFERENCE_VALIDATED",
            "validation/private-reference/",
        )
        if (
            text is None
            or any(value is None or value not in text for value in expected)
            or any(value in text for value in stale)
        ):
            violations.append(
                f"{readme} final release copy does not match marketing manifest"
            )
    return violations


def _released_social_preview_is_truthful(path: Path) -> bool:
    svg = _read_public_text(path)
    return (
        svg is not None
        and "Signed · Auditable · Reproduced on two GB10 systems" in svg
        and "Release certification in progress" not in svg
        and "PRIVATE REFERENCE VALIDATED" not in svg
        and "FORMAL RELEASE PENDING" not in svg
    )


def find_violations(root: Path) -> list[str]:
    root = root.resolve()
    manifest_path = root / "marketing/repository.yaml"
    if not manifest_path.is_file():
        return ["marketing/repository.yaml is missing"]

    try:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        return ["marketing manifest fields are not canonical"]
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_FIELDS:
        return ["marketing manifest fields are not canonical"]

    violations: list[str] = []
    if manifest["schema_version"] != 1:
        violations.append("marketing manifest schema version must be 1")
    if manifest["model"] != "Qwen3.6-35B-A3B":
        violations.append("marketing model must be Qwen3.6-35B-A3B")
    if manifest["draft_model"] != "Qwen3.6-35B-A3B-DFlash":
        violations.append("marketing draft model must be Qwen3.6-35B-A3B-DFlash")
    if manifest["precision"] != "BF16":
        violations.append("marketing precision must be BF16")

    description = manifest["description"]
    if description != CANONICAL_DESCRIPTION:
        violations.append("description is not canonical")
    for value in ("Qwen3.6-35B-A3B", "NVIDIA GB10", "DGX Spark", "SGLang", "DFlash"):
        if not isinstance(description, str) or value not in description:
            violations.append(f"description is missing {value}")

    topics = manifest["topics"]
    if (
        not isinstance(topics, list)
        or not all(isinstance(topic, str) and TOPIC_RE.fullmatch(topic) for topic in topics)
        or len(topics) != len(set(topics))
    ):
        violations.append("topics must be unique lowercase GitHub topics")
    if topics != CANONICAL_TOPICS:
        violations.append("topics are not canonical")

    state = manifest["state"]
    if state == "pre-release":
        if manifest["release"] != "UNRELEASED":
            violations.append("pre-release marketing must remain UNRELEASED")

        reference = manifest["reference"]
        if (
            not isinstance(reference, dict)
            or reference.get("certification_level") != "PRIVATE_REFERENCE_VALIDATED"
        ):
            violations.append("pre-release reference certification is not validated")
        candidate: object = None
        candidate_path = (
            _safe_repository_path(root, reference.get("candidate"))
            if isinstance(reference, dict)
            else None
        )
        if candidate_path is None:
            violations.append("reference candidate path must be repository-relative")
        else:
            try:
                candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        if not isinstance(candidate, dict) or candidate.get("status") != "PRIVATE_REFERENCE_VALIDATED":
            violations.append("pre-release reference candidate is not validated")

        if not isinstance(reference, dict):
            reference = {}
        for profile, key in (("cache-on", "cache_on"), ("cache-off", "cache_off")):
            if not _matches_medians(reference.get(key), _profile_medians(candidate, profile)):
                violations.append(f"{profile} marketing values differ from candidate evidence")
        if not _matches_medians(
            reference.get("cache_on_hit"), _cache_on_hit_medians(candidate)
        ):
            violations.append("cache-on-hit marketing values differ from candidate evidence")

        try:
            english_readme = (root / "README.md").read_text(encoding="utf-8")
        except OSError:
            english_readme = ""
        for profile, key, cache_semantics in REFERENCE_PERFORMANCE_PROFILES:
            row = _reference_performance_row(
                profile, cache_semantics, reference.get(key)
            )
            if row is None or row not in english_readme:
                violations.append(
                    f"README {profile} reference-performance row does not match "
                    "marketing manifest"
                )

        evidence_links = _reference_evidence_links(reference.get("candidate"))
        if evidence_links is None or not all(
            link in english_readme for link in evidence_links
        ):
            violations.append(
                "README reference-performance evidence links do not match "
                "marketing manifest"
            )
    elif state == "released":
        violations.extend(_released_reference_violations(root, manifest))
        reference = manifest["reference"]
        if isinstance(reference, dict):
            violations.extend(_released_readme_violations(root, reference))
    else:
        violations.append("marketing state must be pre-release or released")

    for readme in ("README.md", "README.zh-CN.md"):
        try:
            lead = (root / readme).read_text(encoding="utf-8")[:1200]
        except (OSError, UnicodeError):
            lead = ""
        first_h1 = next(
            (line for line in lead.splitlines() if line.startswith("# ")), ""
        )
        if "Qwen3.6-35B-A3B" not in lead or "Qwen3.6-35B-A3B" not in first_h1:
            violations.append(f"{readme} does not lead with the full model name")

    social_preview = manifest["social_preview"]
    if not isinstance(social_preview, dict):
        social_preview = {}
    if (social_preview.get("width"), social_preview.get("height")) != SOCIAL_PREVIEW_SIZE:
        violations.append("social preview dimensions must be 1280x640")
    svg_path = _safe_repository_path(root, social_preview.get("source"))
    if svg_path is None:
        violations.append("social preview source path must be repository-relative")
    elif not svg_path.is_file():
        violations.append("social preview SVG is missing")
    elif not _svg_is_canonical(svg_path):
        violations.append("social preview SVG has wrong size or model name")
    elif state == "released" and not _released_social_preview_is_truthful(svg_path):
        violations.append("social preview does not claim two-machine reproduction")
    png_path = _safe_repository_path(root, social_preview.get("image"))
    if png_path is None:
        violations.append("social preview image path must be repository-relative")
    elif not png_path.is_file():
        violations.append("social preview PNG is missing")
    else:
        try:
            png_size = _png_size(png_path)
        except ValueError:
            png_size = None
        if png_size != SOCIAL_PREVIEW_SIZE:
            violations.append("social preview PNG must be 1280x640")
        if svg_path is not None and svg_path.is_file():
            source_hash = hashlib.sha256(svg_path.read_bytes()).hexdigest()
            embedded_hash = _png_text_metadata(png_path).get(
                "social-preview-source-sha256"
            )
            if embedded_hash != source_hash:
                violations.append("social preview PNG source hash does not match SVG")

    return violations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    violations = find_violations(args.root)
    for violation in violations:
        print(violation)
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
