from __future__ import annotations

import re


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
