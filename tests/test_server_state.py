from __future__ import annotations

import pytest

from qwen36_repro.server_state import ServerStateError, verify_profile_state


def server_info(*, disabled: bool) -> dict[str, object]:
    return {
        "disable_radix_cache": disabled,
        "mem_fraction_static": 0.75 if disabled else 0.80,
        "mamba_scheduler_strategy": "no_buffer" if disabled else "extra_buffer",
        "speculative_algorithm": "DFLASH",
        "speculative_dflash_block_size": 12,
        "speculative_draft_window_size": 8192,
        "attention_backend": "flashinfer",
        "speculative_draft_attention_backend": "flashinfer",
        "prefill_attention_backend": "flashinfer",
        "decode_attention_backend": "flashinfer",
        "cuda_graph_bs": [1, 2, 4],
    }


def test_active_server_state_proves_each_cache_profile() -> None:
    verify_profile_state(server_info(disabled=False), "cache-on")
    verify_profile_state(server_info(disabled=True), "cache-off")


def test_cache_off_rejects_a_server_with_radix_cache_enabled() -> None:
    info = server_info(disabled=False)
    info["mem_fraction_static"] = 0.75
    info["mamba_scheduler_strategy"] = "no_buffer"
    with pytest.raises(ServerStateError, match="disable_radix_cache"):
        verify_profile_state(info, "cache-off")
