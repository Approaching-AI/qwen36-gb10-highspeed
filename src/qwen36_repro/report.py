from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any


TOKEN_RE = re.compile(r"(?:hf_|ghp_|github_pat_)[A-Za-z0-9_]+")
IP_RE = re.compile(
    r"(?<![\d.])(?:"
    r"10(?:\.\d{1,3}){3}|"
    r"127(?:\.\d{1,3}){3}|"
    r"192\.168(?:\.\d{1,3}){2}|"
    r"172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}"
    r")(?!\.\d)"
)
HOME_RE = re.compile(r"/(?:home|Users)/[^/\s]+")


def redact(value: str) -> str:
    value = TOKEN_RE.sub("[REDACTED_TOKEN]", value)
    value = IP_RE.sub("[REDACTED_IP]", value)
    return HOME_RE.sub("[REDACTED_HOME]", value)


def redact_tree(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, (list, tuple)):
        return [redact_tree(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): redact_tree(item) for key, item in value.items()
        }
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(redact_tree(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
