from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zlib


PLAYWRIGHT_VERSION = "1.56.1"
PLAYWRIGHT_PACKAGE = f"playwright@{PLAYWRIGHT_VERSION}"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SOURCE_HASH_KEYWORD = "social-preview-source-sha256"
SOCIAL_PREVIEW_SIZE = (1280, 640)


def _png_chunks(png_bytes: bytes) -> list[tuple[bytes, bytes]]:
    if not png_bytes.startswith(PNG_SIGNATURE):
        raise ValueError("social preview is not a PNG")
    chunks: list[tuple[bytes, bytes]] = []
    offset = len(PNG_SIGNATURE)
    while offset < len(png_bytes):
        if offset + 12 > len(png_bytes):
            raise ValueError("social preview PNG is truncated")
        length = int.from_bytes(png_bytes[offset : offset + 4], "big")
        chunk_type = png_bytes[offset + 4 : offset + 8]
        chunk_end = offset + 12 + length
        if chunk_end > len(png_bytes):
            raise ValueError("social preview PNG is truncated")
        data = png_bytes[offset + 8 : offset + 8 + length]
        chunks.append((chunk_type, data))
        offset = chunk_end
        if chunk_type == b"IEND":
            if offset != len(png_bytes):
                raise ValueError("social preview PNG has trailing data")
            return chunks
    raise ValueError("social preview PNG is missing IEND")


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    return (
        len(data).to_bytes(4, "big")
        + chunk_type
        + data
        + zlib.crc32(chunk_type + data).to_bytes(4, "big")
    )


def source_hash_from_png(png_bytes: bytes) -> str | None:
    for chunk_type, data in _png_chunks(png_bytes):
        if chunk_type != b"tEXt" or b"\0" not in data:
            continue
        keyword, value = data.split(b"\0", 1)
        if keyword != SOURCE_HASH_KEYWORD.encode("latin-1"):
            continue
        try:
            source_hash = value.decode("ascii")
        except UnicodeDecodeError:
            return None
        return source_hash if len(source_hash) == 64 else None
    return None


def embed_source_hash(png_bytes: bytes, source_hash: str) -> bytes:
    if len(source_hash) != 64 or any(character not in "0123456789abcdef" for character in source_hash):
        raise ValueError("source hash must be a lowercase SHA-256 digest")
    source_chunk = (
        SOURCE_HASH_KEYWORD.encode("latin-1") + b"\0" + source_hash.encode("ascii")
    )
    output = bytearray(PNG_SIGNATURE)
    for chunk_type, data in _png_chunks(png_bytes):
        if chunk_type == b"tEXt" and data.startswith(
            SOURCE_HASH_KEYWORD.encode("latin-1") + b"\0"
        ):
            continue
        if chunk_type == b"IEND":
            output.extend(_png_chunk(b"tEXt", source_chunk))
        output.extend(_png_chunk(chunk_type, data))
    return bytes(output)


def playwright_screenshot_command(root: Path, output: Path) -> list[str]:
    width, height = SOCIAL_PREVIEW_SIZE
    source = (root / "assets/social-preview.svg").resolve().as_uri()
    return [
        "npx",
        "--yes",
        PLAYWRIGHT_PACKAGE,
        "screenshot",
        f"--viewport-size={width},{height}",
        source,
        str(output.resolve()),
    ]


def playwright_render_commands(root: Path, output: Path) -> list[list[str]]:
    return [
        ["npx", "--yes", PLAYWRIGHT_PACKAGE, "install", "chromium"],
        playwright_screenshot_command(root, output),
    ]


def render_social_preview(root: Path, output: Path) -> None:
    root = root.resolve()
    source = root / "assets/social-preview.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    for command in playwright_render_commands(root, output):
        subprocess.run(command, check=True, cwd=root)
    output.write_bytes(
        embed_source_hash(
            output.read_bytes(), hashlib.sha256(source.read_bytes()).hexdigest()
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render and verify the source-bound GitHub social preview."
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--check",
        action="store_true",
        help="render to a temporary file and compare it with the committed PNG",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    committed = root / "assets/social-preview.png"

    if args.check:
        with tempfile.TemporaryDirectory() as directory:
            rendered = Path(directory) / "social-preview.png"
            render_social_preview(root, rendered)
            if not committed.is_file() or rendered.read_bytes() != committed.read_bytes():
                print("social preview PNG is stale; run tools/render_social_preview.py")
                return 1
        print("social preview PNG is current")
        return 0

    render_social_preview(root, committed)
    print(f"rendered {committed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
