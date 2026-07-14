from __future__ import annotations

import json
import math
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen


class Response(Protocol):
    def read(self, size: int = -1) -> bytes: ...
    def __enter__(self) -> Response: ...
    def __exit__(self, *args: object) -> None: ...


class ServerStateError(RuntimeError):
    pass


COMMON_EXPECTED: dict[str, object] = {
    "speculative_algorithm": "DFLASH",
    "speculative_dflash_block_size": 12,
    "speculative_draft_window_size": 8192,
    "attention_backend": "flashinfer",
    "speculative_draft_attention_backend": "flashinfer",
    "prefill_attention_backend": "flashinfer",
    "decode_attention_backend": "flashinfer",
    "cuda_graph_bs": [1, 2, 4],
}
PROFILE_EXPECTED: dict[str, dict[str, object]] = {
    "cache-on": {
        "disable_radix_cache": False,
        "mem_fraction_static": 0.80,
        "mamba_scheduler_strategy": "extra_buffer",
    },
    "cache-off": {
        "disable_radix_cache": True,
        "mem_fraction_static": 0.75,
        "mamba_scheduler_strategy": "no_buffer",
    },
}


def _equal(actual: object, expected: object) -> bool:
    if isinstance(expected, float):
        return isinstance(actual, (int, float)) and math.isclose(
            float(actual),
            expected,
            rel_tol=0,
            abs_tol=1e-9,
        )
    return actual == expected


def verify_profile_state(info: dict[str, Any], profile: str) -> None:
    try:
        expected = COMMON_EXPECTED | PROFILE_EXPECTED[profile]
    except KeyError as error:
        raise ServerStateError(f"unknown profile: {profile}") from error
    mismatches = [
        f"{key}={info.get(key)!r}, expected {value!r}"
        for key, value in expected.items()
        if not _equal(info.get(key), value)
    ]
    if mismatches:
        raise ServerStateError(
            "active server state mismatch: " + "; ".join(mismatches)
        )


def server_info_url(health_url: str) -> str:
    parsed = urlsplit(health_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ServerStateError(f"invalid health URL: {health_url}")
    return urlunsplit((parsed.scheme, parsed.netloc, "/server_info", "", ""))


def verify_server(
    profile: str,
    health_url: str,
    *,
    opener: Any = urlopen,
) -> dict[str, Any]:
    url = server_info_url(health_url)
    try:
        with opener(url, timeout=30) as response:
            value = json.loads(response.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ServerStateError(f"unable to read active server state: {url}") from error
    if not isinstance(value, dict):
        raise ServerStateError("active server state must be a JSON object")
    verify_profile_state(value, profile)
    return value
