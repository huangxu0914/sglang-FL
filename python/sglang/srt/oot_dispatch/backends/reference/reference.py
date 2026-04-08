from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

from sglang.srt.oot_dispatch.backends.base import Backend


class ReferenceBackend(Backend):
    _available: Optional[bool] = None

    @property
    def name(self) -> str:
        return "reference"

    def is_available(self) -> bool:
        if ReferenceBackend._available is None:
            try:
                import torch as _torch  # noqa: F401

                ReferenceBackend._available = True
            except ImportError:
                ReferenceBackend._available = False
        return bool(ReferenceBackend._available)

    def silu_and_mul(self, obj, x: torch.Tensor) -> torch.Tensor:
        from .impl.activation import silu_and_mul_torch

        return silu_and_mul_torch(obj, x)

    def gelu_and_mul(self, obj, x: torch.Tensor) -> torch.Tensor:
        from .impl.activation import gelu_and_mul_torch

        return gelu_and_mul_torch(obj, x)

    def chunk_gated_delta_rule(self, *args, **kwargs):
        from .impl.fla import chunk_gated_delta_rule_reference

        return chunk_gated_delta_rule_reference(*args, **kwargs)

    def fused_recurrent_gated_delta_rule(self, *args, **kwargs):
        from .impl.fla import fused_recurrent_gated_delta_rule_reference

        return fused_recurrent_gated_delta_rule_reference(*args, **kwargs)

    def rms_norm(
        self,
        obj,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        from .impl.normalization import rms_norm_torch

        return rms_norm_torch(obj, x, residual, post_residual_addition)

    def rotary_embedding(
        self,
        obj,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
        fused_set_kv_buffer_arg=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .impl.rotary import rotary_embedding_torch

        return rotary_embedding_torch(
            obj, positions, query, key, offsets, fused_set_kv_buffer_arg
        )

    def attention_backend(self, use_mla: bool = False) -> str:
        if use_mla:
            raise NotImplementedError("Reference backend does not select an MLA backend.")
        return "sglang.srt.layers.attention.torch_native_backend.TorchNativeAttnBackend"
