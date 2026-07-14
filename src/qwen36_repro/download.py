from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import time
from typing import Protocol
from urllib.request import Request, urlopen

from .lockfile import FileSpec, ModelSpec
from .sources import build_url, source_order


class OpenResponse(Protocol):
    status: int

    def read(self, size: int = -1) -> bytes: ...

    def __enter__(self) -> OpenResponse: ...

    def __exit__(self, *args: object) -> None: ...


OpenUrl = Callable[..., OpenResponse]


@dataclass(frozen=True)
class DownloadRecord:
    path: str
    source: str
    size: int
    sha256: str


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid(path: Path, spec: FileSpec) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == spec.size
        and file_sha256(path) == spec.sha256
    )


def _fetch(url: str, part: Path, opener: OpenUrl, timeout: int) -> None:
    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "qwen36-gb10-repro/0.1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(url, headers=headers)
    with opener(request, timeout=timeout) as response:
        append = offset > 0 and response.status == 206
        with part.open("ab" if append else "wb") as handle:
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)


def download_model(
    model: ModelSpec,
    models_root: Path,
    mode: str,
    *,
    opener: OpenUrl = urlopen,
    retries: int = 3,
    timeout: int = 60,
) -> list[DownloadRecord]:
    if retries < 1:
        raise ValueError("retries must be at least one")

    destination = models_root / model.directory
    destination.mkdir(parents=True, exist_ok=True)
    records: list[DownloadRecord] = []

    for spec in model.files:
        target = destination / spec.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if _valid(target, spec):
            records.append(
                DownloadRecord(spec.path, "existing", spec.size, spec.sha256)
            )
            continue

        target.unlink(missing_ok=True)
        part = target.with_name(target.name + ".part")
        if _valid(part, spec):
            part.replace(target)
            records.append(
                DownloadRecord(spec.path, "existing", spec.size, spec.sha256)
            )
            continue
        if part.exists() and part.stat().st_size >= spec.size:
            part.unlink()

        errors: list[str] = []
        selected_source: str | None = None
        for source_name in source_order(mode):
            url = build_url(
                source_name, model.sources[source_name], spec.path
            )
            for attempt in range(1, retries + 1):
                try:
                    _fetch(url, part, opener, timeout)
                    if _valid(part, spec):
                        part.replace(target)
                        selected_source = source_name
                        break
                    errors.append(
                        f"{source_name} attempt {attempt}: checksum mismatch"
                    )
                    part.unlink(missing_ok=True)
                except (OSError, TimeoutError) as error:
                    errors.append(
                        f"{source_name} attempt {attempt}: {error}"
                    )
                    if attempt < retries:
                        time.sleep(min(2 ** (attempt - 1), 4))
            if selected_source is not None:
                break

        if selected_source is None:
            raise RuntimeError(
                f"unable to download {spec.path}: {'; '.join(errors)}"
            )
        records.append(
            DownloadRecord(
                spec.path, selected_source, spec.size, spec.sha256
            )
        )

    if any(
        not _valid(destination / spec.path, spec) for spec in model.files
    ):
        raise RuntimeError(
            f"final model verification failed: {model.directory}"
        )
    return records
