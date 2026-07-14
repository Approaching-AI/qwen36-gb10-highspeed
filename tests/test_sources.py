from qwen36_repro.lockfile import SourceSpec
from qwen36_repro.sources import build_url, source_order


def test_build_huggingface_url_encodes_revision_and_path() -> None:
    source = SourceSpec("Qwen/Qwen3.6-35B-A3B", "a" * 40)
    assert build_url("huggingface", source, "sub dir/config.json") == (
        "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/"
        + "a" * 40
        + "/sub%20dir/config.json"
    )


def test_build_modelscope_url_uses_pinned_revision() -> None:
    source = SourceSpec("z-lab/Qwen3.6-35B-A3B-DFlash", "b" * 40)
    url = build_url("modelscope", source, "model.safetensors")
    assert "Revision=" + "b" * 40 in url
    assert "FilePath=model.safetensors" in url


def test_source_order_is_explicit() -> None:
    assert source_order("auto") == ("huggingface", "modelscope")
    assert source_order("huggingface") == ("huggingface",)
    assert source_order("modelscope") == ("modelscope",)
