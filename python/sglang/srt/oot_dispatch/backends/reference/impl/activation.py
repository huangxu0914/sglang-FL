from __future__ import annotations

import torch
import torch.nn.functional as F


def silu_and_mul_torch(obj, x: torch.Tensor) -> torch.Tensor:
    del obj
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return F.silu(x1) * x2


def gelu_and_mul_torch(obj, x: torch.Tensor) -> torch.Tensor:
    approximate = getattr(obj, "approximate", "none")
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return F.gelu(x1, approximate=approximate) * x2
