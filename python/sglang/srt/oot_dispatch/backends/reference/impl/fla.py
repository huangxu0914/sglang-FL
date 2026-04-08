from __future__ import annotations

from typing import Optional

import torch


def chunk_gated_delta_rule_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: Optional[torch.Tensor],
    initial_state_indices: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.LongTensor],
    head_first: bool,
    use_qk_l2norm_in_kernel: bool,
):
    """Reference implementation: delegates to sglang native Triton kernel, bypassing OOT."""
    from sglang.srt.layers.attention.fla.chunk import ChunkGatedDeltaRuleFunction
    from einops import rearrange

    if head_first:
        q, k, v, beta, g = map(
            lambda x: rearrange(x, "b h t ... -> b t h ..."), (q, k, v, beta, g)
        )
    o, h = ChunkGatedDeltaRuleFunction.apply(
        q, k, v, g, beta, scale,
        initial_state, initial_state_indices, cu_seqlens, use_qk_l2norm_in_kernel,
    )
    if head_first:
        o = rearrange(o, "b t h ... -> b h t ...")
    return o, None, h


def fused_recurrent_gated_delta_rule_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: Optional[torch.Tensor],
    scale: float,
    initial_state_source: Optional[torch.Tensor],
    initial_state_indices: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.LongTensor],
    use_qk_l2norm_in_kernel: bool,
    disable_state_update: bool,
    disable_output_calculation: bool,
    intermediate_states_buffer: Optional[torch.Tensor],
    intermediate_state_indices: Optional[torch.Tensor],
    cache_steps: Optional[int],
    retrieve_parent_token: Optional[torch.Tensor],
):
    """Reference implementation: delegates to sglang native Triton kernel, bypassing OOT."""
    from sglang.srt.layers.attention.fla.fused_recurrent import FusedRecurrentUpdateFunction
    return FusedRecurrentUpdateFunction.apply(
        q, k, v, g, beta, scale,
        initial_state_source, initial_state_indices,
        cu_seqlens, use_qk_l2norm_in_kernel,
        disable_state_update, disable_output_calculation,
        intermediate_states_buffer, intermediate_state_indices,
        cache_steps, retrieve_parent_token,
    )
