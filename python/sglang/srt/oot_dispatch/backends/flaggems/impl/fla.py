from __future__ import annotations

from typing import Optional

import torch


def chunk_gated_delta_rule_flaggems(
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
    try:
        from flag_gems.fused.FLA import chunk_gated_delta_rule_fwd as gems_chunk_fwd
    except (ImportError, AttributeError):
        # flag_gems does not provide FLA; fall back to sglang native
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

    # flag_gems API: (q, k, v, g, beta, scale, initial_state, initial_state_indices[, cu_seqlens])
    # does not accept head_first or use_qk_l2norm_in_kernel; normalise to seq-first before calling.
    from einops import rearrange
    if head_first:
        q, k, v, beta, g = map(
            lambda x: rearrange(x, "b h t ... -> b t h ..."), (q, k, v, beta, g)
        )
    out = gems_chunk_fwd(
        q, k, v, g, beta, scale,
        initial_state, initial_state_indices,
        cu_seqlens,
    )
    o, _, h = out
    if head_first:
        o = rearrange(o, "b t h ... -> b h t ...")
    return o, None, h


def fused_recurrent_gated_delta_rule_flaggems(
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
    try:
        from flag_gems.fused.FLA import fused_recurrent_gated_delta_rule as gems_fused_recurrent
    except (ImportError, AttributeError):
        # flag_gems does not provide FLA; fall back to sglang native
        from sglang.srt.layers.attention.fla.fused_recurrent import FusedRecurrentUpdateFunction
        return FusedRecurrentUpdateFunction.apply(
            q, k, v, g, beta, scale,
            initial_state_source, initial_state_indices,
            cu_seqlens, use_qk_l2norm_in_kernel,
            disable_state_update, disable_output_calculation,
            intermediate_states_buffer, intermediate_state_indices,
            cache_steps, retrieve_parent_token,
        )

    return gems_fused_recurrent(
        q, k, v, g, beta, scale,
        initial_state_source, initial_state_indices,
        cu_seqlens, use_qk_l2norm_in_kernel,
        disable_state_update, disable_output_calculation,
        intermediate_states_buffer, intermediate_state_indices,
        cache_steps, retrieve_parent_token,
    )
