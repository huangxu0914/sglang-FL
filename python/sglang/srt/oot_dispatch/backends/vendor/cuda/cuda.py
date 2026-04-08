from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

from sglang.srt.oot_dispatch.backends.base import Backend


class CudaBackend(Backend):
    @property
    def name(self) -> str:
        return "cuda"

    @property
    def vendor(self) -> Optional[str]:
        return "cuda"

    def is_available(self) -> bool:
        return torch.cuda.is_available()

    def silu_and_mul(self, obj, x: torch.Tensor) -> torch.Tensor:
        from .impl.activation import silu_and_mul_cuda

        return silu_and_mul_cuda(obj, x)

    def gelu_and_mul(self, obj, x: torch.Tensor) -> torch.Tensor:
        from .impl.activation import gelu_and_mul_cuda

        return gelu_and_mul_cuda(obj, x)

    def chunk_gated_delta_rule(self, *args, **kwargs):
        from .impl.fla import chunk_gated_delta_rule_cuda

        return chunk_gated_delta_rule_cuda(*args, **kwargs)

    def fused_recurrent_gated_delta_rule(self, *args, **kwargs):
        from .impl.fla import fused_recurrent_gated_delta_rule_cuda

        return fused_recurrent_gated_delta_rule_cuda(*args, **kwargs)

    def rms_norm(
        self,
        obj,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        from .impl.normalization import rms_norm_cuda

        return rms_norm_cuda(obj, x, residual, post_residual_addition)

    def rotary_embedding(
        self,
        obj,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
        fused_set_kv_buffer_arg=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .impl.rotary import rotary_embedding_cuda

        return rotary_embedding_cuda(
            obj,
            positions,
            query,
            key,
            offsets,
            fused_set_kv_buffer_arg,
        )

    def attention_backend(self, use_mla: bool = False) -> str:
        if use_mla:
            raise NotImplementedError("MLA backend mapping is not enabled in Phase 1.")
        return "sglang.srt.layers.attention.triton_backend.TritonAttnBackend"
