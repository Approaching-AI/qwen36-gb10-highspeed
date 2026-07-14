# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/pull/18595/files#diff-f426a6de78c82ffec568eff6811bfbf0043dab5f87f1a8c0cffdbdcb8a81e035

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl
from triton_kernels.matmul_ogs import (
    FlexCtx,
    FnSpecs,
    FusedActivation,
    GatherIndx,
    PrecisionConfig,
    RoutingData,
    ScatterIndx,
    matmul_ogs,
)
from triton_kernels.numerics import InFlexData
from triton_kernels.swiglu import swiglu_fn

from sglang.srt.utils import is_cuda

logger = logging.getLogger(__name__)

if is_cuda():
    from sglang.jit_kernel.activation import gelu_and_mul, silu_and_mul
else:
    from sgl_kernel import gelu_and_mul, silu_and_mul

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.topk import TopKOutput


def _parse_triton_kernels_constraints(env_name: str) -> Optional[dict]:
    raw_constraints = os.getenv(env_name, "")
    if not raw_constraints:
        return None
    parsed = json.loads(raw_constraints)
    if not isinstance(parsed, dict):
        raise ValueError(f"{env_name} must be a JSON object")
    return parsed


def _get_bool_env(env_name: str) -> bool:
    return os.getenv(env_name, "").strip().lower() in ("1", "true", "yes", "on")


_use_triton_kernels_fused_swiglu = _get_bool_env(
    "SGLANG_TRITON_KERNELS_FUSED_SWIGLU"
)
if _use_triton_kernels_fused_swiglu:
    logger.warning("Forcing triton_kernels matmul_ogs fused SwigLU epilogue")

_use_preallocated_second_output = _get_bool_env(
    "SGLANG_TRITON_KERNELS_PREALLOC_SECOND_OUTPUT"
)
if _use_preallocated_second_output:
    logger.warning("Forcing triton_kernels preallocated second matmul output")


@triton.jit(repr=lambda _: "_sglang_standard_swiglu")
def _sglang_standard_swiglu_fn(input, alpha):
    gate, up = tl.split(tl.reshape(input, (input.shape[0], input.shape[1] // 2, 2)))
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    return (gate / (1 + tl.exp(-alpha * gate))) * up


def _maybe_set_triton_kernels_opt_flags() -> None:
    constraints = {}
    parsed_constraints = _parse_triton_kernels_constraints(
        "SGLANG_TRITON_KERNELS_OPT_FLAGS"
    )
    if parsed_constraints:
        constraints.update(parsed_constraints)

    force_non_persistent = os.getenv(
        "SGLANG_TRITON_KERNELS_FORCE_NON_PERSISTENT", ""
    )
    if force_non_persistent.lower() in ("1", "true", "yes", "on"):
        constraints["is_persistent"] = False

    if not constraints:
        return

    from triton_kernels.matmul_ogs_details.opt_flags import (
        update_opt_flags_constraints,
    )

    update_opt_flags_constraints(constraints)
    logger.warning("Applying triton_kernels matmul_ogs constraints: %s", constraints)


_maybe_set_triton_kernels_opt_flags()


def _maybe_patch_triton_kernels_arch_override() -> None:
    arch = os.getenv("SGLANG_TRITON_KERNELS_ARCH", "").strip()
    if not arch:
        return

    os.environ["TRITON_OVERRIDE_ARCH"] = arch

    from triton_kernels.matmul_ogs_details import opt_flags

    original_make_default_opt_flags_nvidia = opt_flags.make_default_opt_flags_nvidia

    def make_default_opt_flags_nvidia_with_arch(*args, **kwargs):
        flags = original_make_default_opt_flags_nvidia(*args, **kwargs)
        flags.arch = arch
        return flags

    opt_flags.make_default_opt_flags_nvidia = make_default_opt_flags_nvidia_with_arch
    logger.warning("Forcing triton_kernels NVIDIA/TRITON_OVERRIDE_ARCH: %s", arch)


_maybe_patch_triton_kernels_arch_override()


def _maybe_patch_triton_kernels_block_n_override() -> None:
    raw_block_n = os.getenv("SGLANG_TRITON_KERNELS_BLOCK_N", "").strip()
    if not raw_block_n:
        return

    block_n = int(raw_block_n)
    if block_n <= 0:
        raise ValueError("SGLANG_TRITON_KERNELS_BLOCK_N must be positive")

    from triton_kernels.matmul_ogs_details.opt_flags_details import opt_flags_nvidia

    def compute_block_n_override(n, arch, precision_config):
        return block_n, block_n

    opt_flags_nvidia.compute_block_n = compute_block_n_override
    logger.warning("Forcing triton_kernels NVIDIA block_n: %s", block_n)


_maybe_patch_triton_kernels_block_n_override()


def _maybe_patch_triton_kernels_num_warps_override() -> None:
    raw_num_warps = os.getenv("SGLANG_TRITON_KERNELS_NUM_WARPS", "").strip()
    if not raw_num_warps:
        return

    num_warps = int(raw_num_warps)
    if num_warps <= 0:
        raise ValueError("SGLANG_TRITON_KERNELS_NUM_WARPS must be positive")

    from triton_kernels.matmul_ogs_details.opt_flags_details import opt_flags_nvidia

    def compute_num_warps_override(
        block_m, block_n, is_persistent, precision_config
    ):
        return num_warps

    opt_flags_nvidia.compute_num_warps = compute_num_warps_override
    logger.warning("Forcing triton_kernels NVIDIA num_warps: %s", num_warps)


_maybe_patch_triton_kernels_num_warps_override()


_MATMUL_OGS_FIRST_CONSTRAINTS = _parse_triton_kernels_constraints(
    "SGLANG_TRITON_KERNELS_FIRST_OPT_FLAGS"
)
_MATMUL_OGS_SECOND_CONSTRAINTS = _parse_triton_kernels_constraints(
    "SGLANG_TRITON_KERNELS_SECOND_OPT_FLAGS"
)
_HAS_PER_MATMUL_CONSTRAINTS = (
    _MATMUL_OGS_FIRST_CONSTRAINTS is not None
    or _MATMUL_OGS_SECOND_CONSTRAINTS is not None
)

if _HAS_PER_MATMUL_CONSTRAINTS:
    logger.warning(
        "Using per-matmul triton_kernels constraints: first=%s second=%s",
        _MATMUL_OGS_FIRST_CONSTRAINTS,
        _MATMUL_OGS_SECOND_CONSTRAINTS,
    )


def _apply_matmul_ogs_constraints(constraints: Optional[dict]) -> None:
    if not _HAS_PER_MATMUL_CONSTRAINTS:
        return

    from triton_kernels.matmul_ogs_details.opt_flags import (
        reset_opt_flags_constraints,
        update_opt_flags_constraints,
    )

    reset_opt_flags_constraints()
    if constraints:
        update_opt_flags_constraints(constraints)


def quantize(w, dtype, dev, **opt):
    if dtype == "bf16":
        return w.to(torch.bfloat16), InFlexData()


def triton_kernel_moe_forward(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_output: TopKOutput,
    moe_runner_config: MoeRunnerConfig,
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
) -> torch.Tensor:

    from sglang.srt.layers.moe.topk import TopKOutputChecker

    assert TopKOutputChecker.format_is_triton_kernels(topk_output)

    routing_data, gather_idx, scatter_idx = topk_output

    return triton_kernel_fused_experts(
        hidden_states,
        w1,
        w2,
        routing_data,
        gather_idx,
        scatter_idx,
        inplace=False,  # triton kernel doesn't support inplace
        activation=moe_runner_config.activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=use_fp8_w8a8,
        per_channel_quant=per_channel_quant,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
    )


# This is a triton implementation of the fused_experts function
def triton_kernel_fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    routing_data: RoutingData,
    gather_indx: GatherIndx,
    scatter_indx: ScatterIndx,
    inplace: bool = False,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
) -> torch.Tensor:

    assert use_fp8_w8a8 is False, "use_fp8_w8a8 is not supported"
    assert per_channel_quant is False, "per_channel_quant is not supported"
    assert expert_map is None, "expert_map is not supported"
    assert w1_scale is None, "w1_scale is not supported"
    assert w2_scale is None, "w2_scale is not supported"
    assert a1_scale is None, "a1_scale is not supported"
    assert a2_scale is None, "a2_scale is not supported"
    assert block_shape is None, "block_shape is not supported"

    # type check
    assert hidden_states.dtype == torch.bfloat16, "hidden_states must be bfloat16"
    assert w1.dtype == torch.bfloat16, "w1 must be bfloat16"
    assert w2.dtype == torch.bfloat16, "w2 must be bfloat16"

    # Shape check
    assert hidden_states.ndim == 2, "hidden_states must be 2D"
    assert (
        hidden_states.shape[-1] == w1.shape[-2]
    ), f"hidden_states shape[-1] {hidden_states.shape} must be equal to w1 shape[-2] {w1.shape}"
    assert (
        w2.shape[-1] == w1.shape[1]
    ), f"w2 shape[-1] {w2.shape[-1]} must be equal to w1 shape[1] {w1.shape[1]}"

    # feature check
    assert inplace is False, "Inplace is not supported in new triton MoE kernel"

    M, K = hidden_states.shape
    E, _, N = w1.shape
    n_expts_act = routing_data.n_expts_act
    dtype = hidden_states.dtype

    if global_num_experts == -1:
        global_num_experts = E

    _apply_matmul_ogs_constraints(_MATMUL_OGS_FIRST_CONSTRAINTS)

    if _use_triton_kernels_fused_swiglu and activation == "silu":
        act = FusedActivation(
            FnSpecs(
                "sglang_standard_swiglu",
                _sglang_standard_swiglu_fn,
                ("alpha",),
                reduction_n=2,
            ),
            (1.0,),
        )
        intermediate_cache2 = torch.empty(
            (1, M * n_expts_act, N // 2),
            device=hidden_states.device,
            dtype=dtype,
        )
        matmul_ogs(
            hidden_states,
            w1,
            None,
            routing_data,
            gather_indx=gather_indx,
            gammas=routing_data.gate_scal if apply_router_weight_on_input else None,
            fused_activation=act,
            y=intermediate_cache2,
        )
        intermediate_cache2 = intermediate_cache2.view(M * n_expts_act, N // 2)
    else:
        # consistent with default implementation
        intermediate_cache2 = torch.empty(
            (M * n_expts_act, N // 2), device="cuda", dtype=dtype
        )
        intermediate_cache1 = matmul_ogs(
            hidden_states,
            w1,
            None,
            routing_data,
            gather_indx=gather_indx,
            gammas=routing_data.gate_scal if apply_router_weight_on_input else None,
        )

        if activation == "silu":
            silu_and_mul(intermediate_cache1.view(-1, N), intermediate_cache2)
        elif activation == "gelu":
            gelu_and_mul(intermediate_cache1.view(-1, N), intermediate_cache2)
        else:
            raise ValueError(f"Unsupported FusedMoe activation: {activation}")

    _apply_matmul_ogs_constraints(_MATMUL_OGS_SECOND_CONSTRAINTS)
    if _use_preallocated_second_output:
        output = torch.empty(
            (1, M, K), device=hidden_states.device, dtype=hidden_states.dtype
        )
        matmul_ogs(
            intermediate_cache2,
            w2,
            None,
            routing_data,
            scatter_indx=scatter_indx,
            gammas=None if apply_router_weight_on_input else routing_data.gate_scal,
            y=output,
        )
        return output.view(M, K)
    else:
        intermediate_cache3 = matmul_ogs(
            intermediate_cache2,
            w2,
            None,
            routing_data,
            scatter_indx=scatter_indx,
            gammas=None if apply_router_weight_on_input else routing_data.gate_scal,
        )
        return intermediate_cache3


def triton_kernel_moe_with_bias_forward(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_pcg,
    b1: torch.Tensor,
    w2: torch.Tensor,
    w2_pcg,
    b2: torch.Tensor,
    topk_output: TopKOutput,
    moe_runner_config: MoeRunnerConfig,
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
) -> torch.Tensor:
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    assert TopKOutputChecker.format_is_triton_kernels(topk_output)

    routing_data, gather_idx, scatter_idx = topk_output

    return triton_kernel_fused_experts_with_bias(
        hidden_states,
        w1=w1,
        w1_pcg=w1_pcg,
        b1=b1,
        w2=w2,
        w2_pcg=w2_pcg,
        b2=b2,
        routing_data=routing_data,
        gather_indx=gather_idx,
        scatter_indx=scatter_idx,
        inplace=False,  # triton kernel doesn't support inplace
        activation=moe_runner_config.activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=use_fp8_w8a8,
        per_channel_quant=per_channel_quant,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        gemm1_alpha=moe_runner_config.gemm1_alpha,
        gemm1_clamp_limit=moe_runner_config.gemm1_clamp_limit,
    )


def triton_kernel_fused_experts_with_bias(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_pcg,
    b1: torch.Tensor,
    w2: torch.Tensor,
    w2_pcg,
    b2: torch.Tensor,
    routing_data: RoutingData,
    gather_indx: GatherIndx,
    scatter_indx: ScatterIndx,
    inplace: bool = False,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
) -> torch.Tensor:
    assert use_fp8_w8a8 is False, "use_fp8_w8a8 is not supported"
    assert per_channel_quant is False, "per_channel_quant is not supported"
    assert expert_map is None, "expert_map is not supported"
    assert w1_scale is None, "w1_scale is not supported"
    assert w2_scale is None, "w2_scale is not supported"
    assert a1_scale is None, "a1_scale is not supported"
    assert a2_scale is None, "a2_scale is not supported"
    assert block_shape is None, "block_shape is not supported"

    # type check
    assert hidden_states.dtype == torch.bfloat16, "hidden_states must be bfloat16"
    for w in (w1, w2):
        # TODO assert bf16 or mxfp4
        # assert (w.dtype == torch.bfloat16) or check-is-mxfp4, f"w must be bfloat16 or mxfp4 {w1.dtype=}"
        pass

    # Shape check
    assert hidden_states.ndim == 2, "hidden_states must be 2D"
    assert (
        hidden_states.shape[-1] == w1.shape[-2]
    ), f"hidden_states shape[-1] {hidden_states.shape} must be equal to w1 shape[-2] {w1.shape}"
    assert (
        w2.shape[-1] == w1.shape[1]
    ), f"w2 shape[-1] {w2.shape[-1]} must be equal to w1 shape[1] {w1.shape[1]}"

    # feature check
    assert inplace is False, "Inplace is not supported in new triton MoE kernel"

    M, K = hidden_states.shape
    E, _, N = w1.shape
    n_expts_act = routing_data.n_expts_act

    if global_num_experts == -1:
        global_num_experts = E

    # TODO maybe completely remove this branch
    if w1.dtype == torch.bfloat16:
        device = "cuda"
        optg = dict()
        w1, w1_flex = quantize(w1, "bf16", device, **optg)
        w1_pcg = PrecisionConfig(flex_ctx=FlexCtx(rhs_data=w1_flex))

        w2, w2_flex = quantize(w2, "bf16", device, **optg)
        w2_pcg = PrecisionConfig(flex_ctx=FlexCtx(rhs_data=w2_flex))

    act = FusedActivation(
        FnSpecs("swiglu", swiglu_fn, ("alpha", "limit"), reduction_n=2),
        (gemm1_alpha, gemm1_clamp_limit),
    )

    intermediate_cache = torch.empty(
        (1, M * n_expts_act, N // 2),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    output = torch.empty(
        (1, M, K), device=hidden_states.device, dtype=hidden_states.dtype
    )

    matmul_ogs(
        hidden_states,
        w1,
        b1,
        routing_data,
        gather_indx=gather_indx,
        precision_config=w1_pcg,
        gammas=routing_data.gate_scal if apply_router_weight_on_input else None,
        fused_activation=act,
        y=intermediate_cache,
    )

    matmul_ogs(
        intermediate_cache.view(M * n_expts_act, N // 2),
        w2,
        b2,
        routing_data,
        scatter_indx=scatter_indx,
        precision_config=w2_pcg,
        gammas=None if apply_router_weight_on_input else routing_data.gate_scal,
        y=output,
    )
    return output.view(M, K)
