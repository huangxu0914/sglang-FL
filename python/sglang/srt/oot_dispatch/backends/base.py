from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Union

import torch


class Backend(ABC):
    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    def vendor(self) -> Optional[str]:
        return None

    @abstractmethod
    def silu_and_mul(self, obj, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def rms_norm(
        self,
        obj,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        raise NotImplementedError

    @abstractmethod
    def rotary_embedding(
        self,
        obj,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
        fused_set_kv_buffer_arg=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def attention_backend(self, use_mla: bool = False) -> str:
        raise NotImplementedError
