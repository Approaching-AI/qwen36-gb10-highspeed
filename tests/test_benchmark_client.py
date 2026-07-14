import importlib.util
from io import BytesIO
from pathlib import Path


def load_client():
    path = Path("benchmark/runner/client.py")
    spec = importlib.util.spec_from_file_location("bench_client", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_measure_stream_uses_first_token_and_usage() -> None:
    client = load_client()
    response = BytesIO(
        b'data: {"choices":[{"text":"A"}]}\n\n'
        b'data: {"choices":[{"text":"B"}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":100,'
        b'"completion_tokens":2}}\n\n'
        b"data: [DONE]\n\n"
    )
    ticks = iter((0, 1_000_000_000, 3_000_000_000))
    sample = client.consume_stream(response, clock=lambda: next(ticks))
    assert sample["ttft_ms"] == 1000.0
    assert sample["prefill_tps"] == 100.0
    assert sample["decode_tps"] == 0.5


def test_measure_stream_rejects_missing_usage() -> None:
    client = load_client()
    response = BytesIO(
        b'data: {"choices":[{"text":"A"}]}\n\n'
        b"data: [DONE]\n\n"
    )
    ticks = iter((0, 1_000_000_000, 2_000_000_000))
    try:
        client.consume_stream(response, clock=lambda: next(ticks))
    except RuntimeError as error:
        assert "usage" in str(error)
    else:
        raise AssertionError("stream without usage was accepted")
