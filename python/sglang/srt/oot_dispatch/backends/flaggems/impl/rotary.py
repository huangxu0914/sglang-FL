from __future__ import annotations

from typing import Optional

import torch


def rotary_embedding_flaggems(
    obj,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
    fused_set_kv_buffer_arg=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from flag_gems.modules.rotary_embedding import gems_rope_forward

    if fused_set_kv_buffer_arg is not None:
        raise NotImplementedError(
            "FlagGems rotary backend does not support fused_set_kv_buffer_arg."
        )

    if offsets is not None:
        positions = positions + offsets
    position_ids = positions.flatten()

    num_tokens = position_ids.shape[0]

    cos, sin = obj.cos_sin_cache.chunk(2, dim=-1)

    head_size = getattr(obj, "head_size", getattr(obj, "head_dim", 128))
    rotary_dim = cos.shape[-1] * 2

    query_shape = query.shape
    key_shape = key.shape

    query = query.view(num_tokens, -1, head_size)
    key = key.view(num_tokens, -1, head_size)

    if rotary_dim < head_size:
        query_rot = query[..., :rotary_dim]
        key_rot = key[..., :rotary_dim]
        query_pass = query[..., rotary_dim:]
        key_pass = key[..., rotary_dim:]
    else:
        query_rot = query
        key_rot = key

    q_embed, k_embed = gems_rope_forward(
        query_rot,
        key_rot,
        cos,
        sin,
        position_ids=position_ids,
        rotary_interleaved=not obj.is_neox_style,
        inplace=True,
    )

    if rotary_dim < head_size:
        query = torch.cat((q_embed, query_pass), dim=-1)
        key = torch.cat((k_embed, key_pass), dim=-1)
    else:
        query = q_embed
        key = k_embed

    return query.reshape(query_shape), key.reshape(key_shape)