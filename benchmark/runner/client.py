from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import BinaryIO
from urllib.request import Request, urlopen

import yaml


def consume_stream(
    response: BinaryIO,
    *,
    started_ns: int | None = None,
    clock: Callable[[], int] = time.monotonic_ns,
) -> dict[str, float | int]:
    started = clock() if started_ns is None else started_ns
    first_token: int | None = None
    usage: dict[str, int] | None = None
    for line in response:
        if not line.startswith(b"data: "):
            continue
        payload = line[6:].strip()
        if payload == b"[DONE]":
            break
        event = json.loads(payload)
        choices = event.get("choices", [])
        if first_token is None and any(
            choice.get("text")
            or choice.get("delta", {}).get("content")
            for choice in choices
        ):
            first_token = clock()
        if event.get("usage"):
            usage = event["usage"]
    ended = clock()
    if first_token is None or usage is None:
        raise RuntimeError("stream omitted first token or final usage")
    ttft_s = (first_token - started) / 1_000_000_000
    decode_s = (ended - first_token) / 1_000_000_000
    if ttft_s <= 0 or decode_s < 0:
        raise RuntimeError("non-positive streaming measurement interval")
    prompt_tokens = int(usage["prompt_tokens"])
    completion_tokens = int(usage["completion_tokens"])
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft_s * 1000,
        "prefill_tps": prompt_tokens / ttft_s,
        "decode_tps": (
            max(completion_tokens - 1, 0) / decode_s
            if decode_s
            else 0.0
        ),
    }


def measure(
    endpoint: str,
    request_data: dict[str, object],
) -> dict[str, float | int]:
    timeout = int(request_data.get("timeout_seconds", 900))
    payload = {
        key: value
        for key, value in request_data.items()
        if key != "timeout_seconds"
    }
    payload |= {
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic_ns()
    with urlopen(request, timeout=timeout) as response:
        return consume_stream(response, started_ns=started)


def clear_cache(url: str) -> None:
    request = Request(
        url,
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(
                f"cache clear failed with HTTP {response.status}"
            )


def run(workload: dict[str, object]) -> list[dict[str, object]]:
    endpoint = str(workload["endpoint"])
    requests = list(workload["requests"])  # type: ignore[arg-type]
    warmup_requests = list(workload["warmup_requests"])  # type: ignore[arg-type]
    clear_cache_url = str(workload["clear_cache_url"])
    concurrency = int(workload["concurrency"])  # type: ignore[arg-type]
    warmup_keys = {
        json.dumps(item, sort_keys=True) for item in warmup_requests
    }
    request_keys = {json.dumps(item, sort_keys=True) for item in requests}
    if warmup_keys & request_keys:
        raise ValueError("warmup and measured requests must be distinct")

    rows: list[dict[str, object]] = []
    for round_number in range(1, 4):
        clear_cache(clear_cache_url)
        for request_data in warmup_requests:
            measure(endpoint, request_data)
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            samples = list(
                executor.map(
                    lambda item: measure(endpoint, item),
                    requests,
                )
            )
        rows.extend(
            {
                "round": round_number,
                "request": index,
                **sample,
            }
            for index, sample in enumerate(samples)
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workload = yaml.safe_load(args.workload.read_text(encoding="utf-8"))
    rows = run(workload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(rows, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
