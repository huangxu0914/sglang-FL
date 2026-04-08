from __future__ import annotations

import torch


def silu_and_mul_cuda(obj, x: torch.Tensor) -> torch.Tensor:
    return obj.forward_cuda(x)


def gelu_and_mul_cuda(obj, x: torch.Tensor) -> torch.Tensor:
    return obj.forward_cuda(x)
