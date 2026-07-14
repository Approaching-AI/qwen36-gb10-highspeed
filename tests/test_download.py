from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

from qwen36_repro.download import download_model
from qwen36_repro.lockfile import FileSpec, ModelSpec, SourceSpec


class Response(BytesIO):
    def __init__(self, payload: bytes, status: int = 200) -> None:
        super().__init__(payload)
        self.status = status

    def __enter__(self) -> Response:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def model_for(payload: bytes) -> ModelSpec:
    return ModelSpec(
        directory="model",
        sources={
            "huggingface": SourceSpec("org/model", "a" * 40),
            "modelscope": SourceSpec("org/model", "b" * 40),
        },
        files=(
            FileSpec("weights.bin", len(payload), sha256(payload).hexdigest()),
        ),
    )


def test_download_falls_back_and_records_source(tmp_path: Path) -> None:
    payload = b"correct bytes"
    calls: list[str] = []

    def opener(request: object, timeout: int) -> Response:
        assert timeout == 60
        url = request.full_url  # type: ignore[attr-defined]
        calls.append(url)
        if "huggingface.co" in url:
            raise OSError("network unavailable")
        return Response(payload)

    records = download_model(
        model_for(payload), tmp_path, "auto", opener=opener, retries=1
    )
    assert (tmp_path / "model/weights.bin").read_bytes() == payload
    assert records[0].source == "modelscope"
    assert len(calls) == 2


def test_download_reuses_verified_file(tmp_path: Path) -> None:
    payload = b"already complete"
    target = tmp_path / "model/weights.bin"
    target.parent.mkdir()
    target.write_bytes(payload)

    def fail_on_network(*_args: object, **_kwargs: object) -> Response:
        raise AssertionError("network used")

    records = download_model(
        model_for(payload), tmp_path, "auto", opener=fail_on_network
    )
    assert records[0].source == "existing"


def test_download_resumes_partial_file_with_range(tmp_path: Path) -> None:
    payload = b"0123456789"
    partial = tmp_path / "model/weights.bin.part"
    partial.parent.mkdir()
    partial.write_bytes(payload[:4])

    def opener(request: object, timeout: int) -> Response:
        assert timeout == 60
        assert request.get_header("Range") == "bytes=4-"  # type: ignore[attr-defined]
        return Response(payload[4:], status=206)

    records = download_model(
        model_for(payload),
        tmp_path,
        "huggingface",
        opener=opener,
        retries=1,
    )
    assert (tmp_path / "model/weights.bin").read_bytes() == payload
    assert not partial.exists()
    assert records[0].source == "huggingface"
