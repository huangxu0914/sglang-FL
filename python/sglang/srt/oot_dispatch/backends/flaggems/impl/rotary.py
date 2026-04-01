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
    cos, sin = obj.cos_sin_cache.chunk(2, dim=-1)

    return gems_rope_forward(
        query,
        key,
        cos,
        sin,
        position_ids=position_ids,
        rotary_interleaved=not obj.is_neox_style,
        inplace=True,
    )
