from __future__ import annotations

import json
import re
from typing import Any


PRIVATE_IP_RE = re.compile(
    r"(?<![\d.])(?:"
    r"10(?:\.\d{1,3}){3}|"
    r"192\.168(?:\.\d{1,3}){2}|"
    r"172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}"
    r")(?!\.\d)"
)
HOME_RE = re.compile(r"/(?:home|Users)/[^/\s]+")
TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "hf"
    + r"_[A-Za-z0-9]{20,}|"
    + "ghp"
    + r"_[A-Za-z0-9]{20,}|"
    + "github"
    + r"_pat_[A-Za-z0-9_]{20,}"
    + r")(?![A-Za-z0-9_])"
)
PASSWORD_RE = re.compile(
    r"(?i)\b(?:password|passwd|secret)\s*[:=]\s*"
    r"(?!\$\{|<|\[REDACTED)[\"']?[^\s\"']{6,}"
)

PUBLIC_TEXT_CHECKS = (
    (PRIVATE_IP_RE, "private IPv4 value"),
    (HOME_RE, "private home path"),
    (TOKEN_RE, "access token"),
    (PASSWORD_RE, "password assignment"),
)


class PublicEvidenceError(ValueError):
    pass


def assert_public_text(text: str, label: str) -> None:
    for pattern, description in PUBLIC_TEXT_CHECKS:
        if pattern.search(text):
            raise PublicEvidenceError(
                f"{label} contains {description}"
            )


def _assert_public_value(
    value: object,
    label: str,
    *,
    public_ipv4_spans: tuple[tuple[int, int], ...] = (),
    ignored_descriptions: frozenset[str] = frozenset(),
    cpe_structural_colons: bool = False,
) -> None:
    text = str(value)
    for pattern, description in PUBLIC_TEXT_CHECKS:
        if description in ignored_descriptions:
            continue
        checked_text = text
        if description == "private IPv4 value" and public_ipv4_spans:
            chars = list(checked_text)
            for start, end in public_ipv4_spans:
                chars[start:end] = "X" * (end - start)
            checked_text = "".join(chars)
        elif description == "password assignment" and cpe_structural_colons:
            checked_text = re.sub(r"(?<!\\):", "|", checked_text)
        if pattern.search(checked_text):
            raise PublicEvidenceError(f"{label} contains {description}")


def _cpe_component_spans(value: str) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    start = 0
    escaped = False
    for index, character in enumerate(value):
        if character == ":" and not escaped:
            spans.append((start, index))
            start = index + 1
        if character == "\\" and not escaped:
            escaped = True
        else:
            escaped = False
    spans.append((start, len(value)))
    return tuple(spans)


def _private_ipv4_spans_in_fragments(
    value: str,
    fragments: list[str],
) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    for fragment in fragments:
        start = 0
        while True:
            offset = value.find(fragment, start)
            if offset < 0:
                break
            spans.extend(
                (offset + match.start(), offset + match.end())
                for match in PRIVATE_IP_RE.finditer(fragment)
            )
            start = offset + len(fragment)
    return tuple(dict.fromkeys(spans))


def assert_public_spdx_document(document: object, label: str) -> None:
    if not isinstance(document, dict):
        raise PublicEvidenceError(f"{label} must be a JSON object")
    packages = document.get("packages")
    package_versions: dict[int, tuple[str, tuple[str, ...]]] = {}
    file_version_fragments: list[str] = []
    if isinstance(packages, list):
        for index, package in enumerate(packages):
            if not isinstance(package, dict):
                continue
            name = str(package.get("name", ""))
            version = str(package.get("versionInfo", ""))
            matches = tuple(
                dict.fromkeys(
                    match.group() for match in PRIVATE_IP_RE.finditer(version)
                )
            )
            package_versions[index] = (version, matches)
            if matches and name and version:
                normalized_name = re.sub(r"[-.]+", "_", name)
                file_version_fragments.extend(
                    (
                        f"{normalized_name}-{version}.dist-info",
                        f"{name}-{version}.dist-info",
                    )
                )

    def walk(value: object, path: tuple[object, ...]) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, (*path, key))
            return
        if isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, (*path, index))
            return
        if not isinstance(value, str):
            return

        public_ipv4_spans: tuple[tuple[int, int], ...] = ()
        ignored_descriptions: frozenset[str] = frozenset()
        cpe_structural_colons = False
        if len(path) >= 3 and path[0] == "packages" and isinstance(path[1], int):
            version, version_matches = package_versions.get(path[1], ("", ()))
            key = path[-1]
            if key == "versionInfo" and value == version:
                public_ipv4_spans = tuple(
                    (match.start(), match.end())
                    for match in PRIVATE_IP_RE.finditer(value)
                )
            elif key == "referenceLocator" and value.startswith(("cpe:", "pkg:")):
                if value.startswith("pkg:"):
                    purl_version = re.match(r"^pkg:[^@?#]+@([^?#]+)", value)
                    if (
                        purl_version is not None
                        and version_matches
                        and purl_version.group(1) == version
                    ):
                        public_ipv4_spans = tuple(
                            (
                                purl_version.start(1) + match.start(),
                                purl_version.start(1) + match.end(),
                            )
                            for match in PRIVATE_IP_RE.finditer(version)
                        )
                else:
                    component_spans = _cpe_component_spans(value)
                    cpe_structural_colons = (
                        len(component_spans) == 13
                        and value.startswith("cpe:2.3:")
                    )
                    if cpe_structural_colons and version_matches:
                        start, end = component_spans[5]
                        escaped_version = re.sub(r"([:+])", r"\\\1", version)
                        if value[start:end] in {version, escaped_version}:
                            public_ipv4_spans = tuple(
                                (start + match.start(), start + match.end())
                                for match in PRIVATE_IP_RE.finditer(version)
                            )
            elif key == "sourceInfo":
                fragments = [
                    fragment
                    for fragment in file_version_fragments
                    if fragment in value
                ]
                public_ipv4_spans = _private_ipv4_spans_in_fragments(
                    value,
                    fragments,
                )
        elif len(path) >= 3 and path[0] == "files" and path[-1] == "fileName":
            fragments = [
                fragment
                for fragment in file_version_fragments
                if fragment in value
            ]
            public_ipv4_spans = _private_ipv4_spans_in_fragments(
                value,
                fragments,
            )
        _assert_public_value(
            value,
            f"{label} field {'/'.join(map(str, path))}",
            public_ipv4_spans=public_ipv4_spans,
            ignored_descriptions=ignored_descriptions,
            cpe_structural_colons=cpe_structural_colons,
        )

    walk(document, ())


def assert_public_vulnerability_document(document: object, label: str) -> None:
    if not isinstance(document, dict):
        raise PublicEvidenceError(f"{label} must be a JSON object")

    def walk(value: object, path: tuple[object, ...]) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, (*path, key))
            return
        if isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, (*path, index))
            return
        if not isinstance(value, str):
            return
        ignored_descriptions: frozenset[str] = frozenset()
        if (
            len(path) == 5
            and path[0] in {"matches", "ignoredMatches"}
            and isinstance(path[1], int)
            and path[2] == "relatedVulnerabilities"
            and isinstance(path[3], int)
            and path[4] == "description"
        ):
            ignored_descriptions = frozenset(
                {"private IPv4 value", "private home path"}
            )
        cpe_structural_colons = False
        if (
            len(path) >= 2
            and path[-2] == "cpes"
            and isinstance(path[-1], int)
            and value.startswith("cpe:2.3:")
        ):
            cpe_structural_colons = len(_cpe_component_spans(value)) == 13
        _assert_public_value(
            value,
            f"{label} field {'/'.join(map(str, path))}",
            ignored_descriptions=ignored_descriptions,
            cpe_structural_colons=cpe_structural_colons,
        )

    walk(document, ())


def load_and_assert_public_json(
    text: str,
    label: str,
    *,
    document_type: str | None = None,
) -> Any:
    document = json.loads(text)
    if document_type == "spdx":
        assert_public_spdx_document(document, label)
    elif document_type == "vulnerability":
        assert_public_vulnerability_document(document, label)
    else:
        assert_public_text(text, label)
    return document
