from __future__ import annotations

from typing import Optional

import torch


def rotary_embedding_torch(
    obj,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
    fused_set_kv_buffer_arg=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return obj.forward_native(positions, query, key, offsets, fused_set_kv_buffer_arg)
