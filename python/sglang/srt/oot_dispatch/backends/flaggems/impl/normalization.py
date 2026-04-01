from __future__ import annotations

from typing import Optional, Tuple, Union

import torch


def rms_norm_flaggems(
    obj,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    post_residual_addition: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    from flag_gems.modules.normalization import gems_rms_forward

    if residual is not None and post_residual_addition is not None:
        residual = residual + post_residual_addition

    return gems_rms_forward(x, residual, obj.weight, obj.variance_epsilon)
