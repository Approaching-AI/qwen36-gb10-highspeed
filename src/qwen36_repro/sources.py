from __future__ import annotations

from urllib.parse import quote, urlencode

from .lockfile import SourceSpec


def source_order(mode: str) -> tuple[str, ...]:
    choices = {
        "auto": ("huggingface", "modelscope"),
        "huggingface": ("huggingface",),
        "modelscope": ("modelscope",),
    }
    try:
        return choices[mode]
    except KeyError as error:
        raise ValueError(f"unknown model source mode: {mode}") from error


def build_url(kind: str, source: SourceSpec, file_path: str) -> str:
    repo = quote(source.repo, safe="/")
    revision = quote(source.revision, safe="")
    path = quote(file_path, safe="/")
    if kind == "huggingface":
        return f"https://huggingface.co/{repo}/resolve/{revision}/{path}"
    if kind == "modelscope":
        query = urlencode(
            {"Revision": source.revision, "FilePath": file_path}
        )
        return f"https://modelscope.cn/api/v1/models/{repo}/repo?{query}"
    raise ValueError(f"unknown model source kind: {kind}")
