# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0
# ==============================================================================
"""Qwen3.6/GB10 scheduler-profile timestamp sidecar instrumentation.

This module is intentionally independent from request metrics. It is enabled
only by an environment variable and writes compact JSONL records for offline
R5f attribution of the TTFT work outside the torch profiler window.
"""

from __future__ import annotations

import json
import os
import socket
import time
from typing import Any, Iterable, Optional

ENABLE_ENV = "SGLANG_QWEN36_SCHED_PROFILE_TIMESTAMPS"
PATH_ENV = "SGLANG_QWEN36_SCHED_PROFILE_TIMESTAMPS_PATH"
DEFAULT_PATH = "/tmp/sglang-qwen36-scheduler-profile-timestamps.jsonl"
SCHEMA_VERSION = 1

_HOSTNAME = socket.gethostname()


def _env_bool(value: Optional[str]) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


_ENABLED = _env_bool(os.environ.get(ENABLE_ENV))


def enabled() -> bool:
    return _ENABLED


def _event_path() -> str:
    return os.environ.get(PATH_ENV, DEFAULT_PATH)


def _as_list(value: Any) -> Optional[list[Any]]:
    if value is None:
        return None
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _safe_len(value: Any) -> Optional[int]:
    try:
        return len(value)
    except Exception:
        return None


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        return None


def _safe_input_len(obj: Any) -> Optional[int]:
    input_ids = getattr(obj, "input_ids", None)
    if input_ids is None:
        input_ids = getattr(obj, "origin_input_ids", None)
    if input_ids is None:
        return None
    if isinstance(input_ids, (list, tuple)) and input_ids:
        first = input_ids[0]
        if isinstance(first, (list, tuple)):
            return len(first)
    return _safe_len(input_ids)


def _safe_output_len(obj: Any) -> Optional[int]:
    return _safe_len(getattr(obj, "output_ids", None))


def _forward_mode_name(value: Any) -> Optional[str]:
    if value is None:
        return None
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else str(value)


def _extract_rids(obj: Any) -> list[str]:
    if obj is None:
        return []
    if hasattr(obj, "batch"):
        rids: list[str] = []
        for item in getattr(obj, "batch") or []:
            rids.extend(_extract_rids(item))
        return rids
    if hasattr(obj, "reqs"):
        return [str(req.rid) for req in (getattr(obj, "reqs") or []) if hasattr(req, "rid")]
    rids = getattr(obj, "rids", None)
    if rids is not None:
        return [str(rid) for rid in _as_list(rids) or []]
    rid = getattr(obj, "rid", None)
    if rid is None:
        return []
    return [str(item) for item in _as_list(rid) or []]


def _req_lens(reqs: Iterable[Any]) -> tuple[list[int], list[int]]:
    input_lens: list[int] = []
    output_lens: list[int] = []
    for req in reqs:
        input_len = _safe_input_len(req)
        output_len = _safe_output_len(req)
        if input_len is not None:
            input_lens.append(input_len)
        if output_len is not None:
            output_lens.append(output_len)
    return input_lens, output_lens


def _safe_int_list(value: Any) -> Optional[list[int]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        result: list[int] = []
        for item in value:
            item_int = _safe_int(item)
            if item_int is not None:
                result.append(item_int)
        return result
    return None


def _add_batch_shape_extra(extra: dict[str, Any], obj: Any) -> None:
    for name in (
        "forward_iter",
        "split_index",
        "split_forward_count",
        "is_prefill_only",
        "is_extend_in_batch",
        "all_extend_in_batch",
    ):
        value = getattr(obj, name, None)
        if value is not None:
            extra[name] = value if isinstance(value, bool) else _safe_int(value)

    for attr, key in (
        ("extend_lens", "extend_lens"),
        ("prefix_lens", "prefix_lens"),
        ("extend_seq_lens", "extend_seq_lens"),
        ("extend_prefix_lens", "extend_prefix_lens"),
    ):
        value = _safe_int_list(getattr(obj, attr, None))
        if value is not None:
            extra[key] = value

    reqs = list(getattr(obj, "reqs", None) or [])
    if reqs:
        is_chunked = []
        extend_input_lens = []
        prefix_lens = []
        for req in reqs:
            chunk_value = _safe_int(getattr(req, "is_chunked", None))
            if chunk_value is not None:
                is_chunked.append(chunk_value)
            extend_len = _safe_int(getattr(req, "extend_input_len", None))
            if extend_len is not None:
                extend_input_lens.append(extend_len)
            prefix_len = _safe_len(getattr(req, "prefix_indices", None))
            if prefix_len is not None:
                prefix_lens.append(prefix_len)
        if is_chunked:
            extra["req_is_chunked"] = is_chunked
        if extend_input_lens:
            extra["req_extend_input_lens"] = extend_input_lens
        if prefix_lens:
            extra["req_prefix_lens"] = prefix_lens

    chunked_req = getattr(obj, "chunked_req", None)
    if chunked_req is not None:
        chunked_extra: dict[str, Any] = {}
        rid = getattr(chunked_req, "rid", None)
        if rid is not None:
            chunked_extra["rid"] = str(rid)
        for attr, key in (
            ("is_chunked", "is_chunked"),
            ("extend_input_len", "extend_input_len"),
        ):
            value = _safe_int(getattr(chunked_req, attr, None))
            if value is not None:
                chunked_extra[key] = value
        prefix_len = _safe_len(getattr(chunked_req, "prefix_indices", None))
        if prefix_len is not None:
            chunked_extra["prefix_len"] = prefix_len
        if chunked_extra:
            extra["chunked_req"] = chunked_extra


def _write_jsonl(payload: dict[str, Any]) -> None:
    try:
        path = _event_path()
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        line = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except Exception:
        # Diagnostic sidecar only: instrumentation must never perturb serving.
        return


def record_event(
    event: str,
    *,
    role: str,
    rid: Optional[str] = None,
    rids: Optional[list[str]] = None,
    batch_size: Optional[int] = None,
    forward_mode: Any = None,
    extra: Optional[dict[str, Any]] = None,
) -> None:
    if not _ENABLED:
        return
    event_rids = rids if rids is not None else ([str(rid)] if rid is not None else [])
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event": event,
        "role": role,
        "pid": os.getpid(),
        "hostname": _HOSTNAME,
        "perf_counter_ns": time.perf_counter_ns(),
        "time_ns": time.time_ns(),
        "rids": event_rids,
    }
    if batch_size is not None:
        payload["batch_size"] = int(batch_size)
    mode = _forward_mode_name(forward_mode)
    if mode is not None:
        payload["forward_mode"] = mode
    if extra:
        payload["extra"] = extra
    _write_jsonl(payload)


def record_obj_event(event: str, obj: Any, *, role: str) -> None:
    if not _ENABLED:
        return
    extra: dict[str, Any] = {}
    if hasattr(obj, "batch"):
        batch = list(getattr(obj, "batch") or [])
        input_lens = [_safe_input_len(item) for item in batch]
        extra["input_lens"] = [item for item in input_lens if item is not None]
        batch_size = len(batch)
    else:
        input_len = _safe_input_len(obj)
        if input_len is not None:
            extra["input_lens"] = [input_len]
        batch_size = len(_extract_rids(obj)) or None
    record_event(
        event,
        role=role,
        rids=_extract_rids(obj),
        batch_size=batch_size,
        extra=extra or None,
    )


def record_reqs_event(
    event: str,
    reqs: Iterable[Any],
    *,
    role: str,
    extra: Optional[dict[str, Any]] = None,
) -> None:
    if not _ENABLED:
        return
    req_list = list(reqs)
    input_lens, output_lens = _req_lens(req_list)
    event_extra = dict(extra or {})
    if input_lens:
        event_extra["input_lens"] = input_lens
    if output_lens:
        event_extra["output_lens"] = output_lens
    record_event(
        event,
        role=role,
        rids=[str(req.rid) for req in req_list if hasattr(req, "rid")],
        batch_size=len(req_list),
        extra=event_extra or None,
    )


def record_schedule_batch_event(
    event: str,
    batch: Any,
    *,
    role: str,
    extra: Optional[dict[str, Any]] = None,
) -> None:
    if not _ENABLED or batch is None:
        return
    reqs = list(getattr(batch, "reqs", None) or [])
    event_extra = dict(extra or {})
    if getattr(batch, "extend_num_tokens", None) is not None:
        event_extra["extend_num_tokens"] = int(batch.extend_num_tokens)
    if getattr(batch, "seq_lens_sum", None) is not None:
        event_extra["seq_lens_sum"] = int(batch.seq_lens_sum)
    _add_batch_shape_extra(event_extra, batch)
    record_event(
        event,
        role=role,
        rids=[str(req.rid) for req in reqs if hasattr(req, "rid")],
        batch_size=len(reqs) if reqs else None,
        forward_mode=getattr(batch, "forward_mode", None),
        extra=event_extra or None,
    )


def record_model_worker_batch_event(
    event: str,
    model_worker_batch: Any,
    *,
    role: str,
    extra: Optional[dict[str, Any]] = None,
) -> None:
    if not _ENABLED or model_worker_batch is None:
        return
    reqs = list(getattr(model_worker_batch, "reqs", None) or [])
    event_extra = dict(extra or {})
    if getattr(model_worker_batch, "extend_num_tokens", None) is not None:
        event_extra["extend_num_tokens"] = int(model_worker_batch.extend_num_tokens)
    if getattr(model_worker_batch, "seq_lens_sum", None) is not None:
        event_extra["seq_lens_sum"] = int(model_worker_batch.seq_lens_sum)
    if getattr(model_worker_batch, "extend_seq_lens", None) is not None:
        event_extra["extend_seq_lens"] = list(model_worker_batch.extend_seq_lens)
    _add_batch_shape_extra(event_extra, model_worker_batch)
    batch_size = len(reqs) if reqs else _safe_len(getattr(model_worker_batch, "seq_lens_cpu", None))
    record_event(
        event,
        role=role,
        rids=[str(req.rid) for req in reqs if hasattr(req, "rid")],
        batch_size=batch_size,
        forward_mode=getattr(model_worker_batch, "forward_mode", None),
        extra=event_extra or None,
    )


def record_first_token_output_event(event: str, output: Any, *, role: str) -> None:
    if not _ENABLED:
        return
    rids = [str(rid) for rid in (getattr(output, "rids", None) or [])]
    completion_tokens = getattr(output, "completion_tokens", None)
    selected: list[str] = []
    if isinstance(completion_tokens, (list, tuple)):
        for rid, count in zip(rids, completion_tokens):
            try:
                count_i = int(count)
            except Exception:
                continue
            if count_i == 1:
                selected.append(rid)
    else:
        selected = rids
    if selected:
        record_event(
            event,
            role=role,
            rids=selected,
            batch_size=len(selected),
            extra={"completion_tokens": list(completion_tokens or [])}
            if completion_tokens is not None
            else None,
        )
