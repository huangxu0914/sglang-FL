from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton.language as tl

from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import TopKOutputChecker
from sglang.srt.layers.moe.fused_moe_triton.fused_moe_triton_config import (
    get_config_dtype_str,
    try_get_optimal_moe_config,
)
from sglang.srt.layers.moe.fused_moe_triton.fused_moe_triton_kernels import (
    invoke_fused_moe_kernel,
)

from .flops import FLOps


def fused_experts(
    layer: torch.nn.Module,
    dispatch_output: StandardDispatchOutput,
) -> StandardCombineInput:
    hidden_states = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    if not TopKOutputChecker.format_is_standard(topk_output):
        raise TypeError(
            "MoE OOT helper currently requires StandardTopKOutput, "
            f"got {type(topk_output).__name__}."
        )

    topk_weights, topk_ids, _ = topk_output
    moe_runner_config = layer.moe_runner_config
    assert hidden_states.device == layer.w13_weight.device == layer.w2_weight.device, (
        "Hidden states and expert weights must be on the same device"
    )
    assert hidden_states.device.type != "cpu", (
        "MoE OOT helper requires a Triton-capable device"
    )
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert layer.w13_weight.stride(-1) == 1, "Stride of last dimension must be 1"
    assert layer.w2_weight.stride(-1) == 1, "Stride of last dimension must be 1"
    assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]

    num_tokens, _ = hidden_states.shape
    _, n_width, _ = layer.w13_weight.shape
    topk = topk_ids.shape[1]
    num_experts = getattr(layer, "num_local_experts", None)
    if num_experts is None:
        num_experts = getattr(layer, "num_experts")
    assert hidden_states.size(1) == layer.w13_weight.size(2), "Hidden size mismatch"
    filter_expert = (
        moe_runner_config.num_experts is None
        or moe_runner_config.num_experts != moe_runner_config.num_local_experts
    )

    config_dtype = get_config_dtype_str(dtype=hidden_states.dtype)
    get_config = functools.partial(
        try_get_optimal_moe_config,
        layer.w13_weight.shape,
        layer.w2_weight.shape,
        topk,
        config_dtype,
        return_down_config=True,
    )
    config, (down_config, _) = get_config(num_tokens)
    if hidden_states.dtype == torch.bfloat16:
        compute_type = tl.bfloat16
    elif hidden_states.dtype == torch.float16:
        compute_type = tl.float16
    elif hidden_states.dtype == torch.float32:
        compute_type = tl.float32
    else:
        raise ValueError(f"Unsupported compute_type: {hidden_states.dtype}")

    intermediate_cache1 = torch.empty(
        (num_tokens * topk, n_width),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    intermediate_cache3 = torch.empty(
        (num_tokens, topk, layer.w2_weight.shape[1]),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    out_hidden_states = torch.empty_like(hidden_states)

    sorted_token_ids, expert_ids, num_tokens_post_padded = FLOps.moe_align_block_size(
        topk_ids, config["BLOCK_SIZE_M"], num_experts
    )

    invoke_fused_moe_kernel(
        hidden_states,
        layer.w13_weight,
        getattr(layer, "w13_weight_bias", None),
        intermediate_cache1,
        None,
        None,
        None,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        moe_runner_config.apply_router_weight_on_input,
        topk,
        config,
        compute_type=compute_type,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        block_shape=None,
        filter_expert=filter_expert,
    )

    if moe_runner_config.activation == "silu" and moe_runner_config.is_gated:
        intermediate_cache2 = FLOps.silu_and_mul(intermediate_cache1)
    elif moe_runner_config.activation == "gelu" and moe_runner_config.is_gated:
        intermediate_cache2 = FLOps.gelu_and_mul(intermediate_cache1)
    elif moe_runner_config.activation == "silu" and not moe_runner_config.is_gated:
        intermediate_cache2 = F.silu(intermediate_cache1)
    elif moe_runner_config.activation == "gelu" and not moe_runner_config.is_gated:
        intermediate_cache2 = F.gelu(intermediate_cache1)
    else:
        raise ValueError(
            f"Unsupported activation={moe_runner_config.activation}, "
            f"is_gated={moe_runner_config.is_gated}."
        )

    invoke_fused_moe_kernel(
        intermediate_cache2,
        layer.w2_weight,
        getattr(layer, "w2_weight_bias", None),
        intermediate_cache3,
        None,
        None,
        None,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        not moe_runner_config.apply_router_weight_on_input,
        1,
        down_config or config,
        compute_type=compute_type,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        block_shape=None,
        filter_expert=filter_expert,
    )

    FLOps.moe_sum(
        intermediate_cache3,
        out_hidden_states,
        moe_runner_config.routed_scaling_factor or 1.0,
    )
    return StandardCombineInput(hidden_states=out_hidden_states)
