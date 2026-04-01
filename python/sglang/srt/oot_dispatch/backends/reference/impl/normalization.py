from __future__ import annotations

from typing import Optional, Tuple, Union

import torch


def rms_norm_torch(
    obj,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    post_residual_addition: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    return obj.forward_native(x, residual, post_residual_addition)
