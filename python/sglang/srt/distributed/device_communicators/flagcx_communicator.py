# Copyright (c) 2025 BAAI. All rights reserved.
# FlagCX communicator adapter for sglang's GroupCoordinator.
# Provides the same method surface as PyNcclCommunicator so it can be slotted
# into the existing all_reduce / send / recv dispatch in parallel_state.py.

import logging
from typing import Optional, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

from sglang.srt.distributed.device_communicators.flagcx import (
    PyFlagcxCommunicator,
    is_flagcx_available,
)
from sglang.srt.distributed.utils import StatelessProcessGroup

logger = logging.getLogger(__name__)


class FlagCXCommunicator:
    """High-level FlagCX communicator for sglang's GroupCoordinator.

    Wraps PyFlagcxCommunicator and provides the same interface used by
    PyNcclCommunicator in parallel_state.py.  Falls back transparently to
    torch.distributed when FlagCX is unavailable or disabled.

    Controlled by:
        FLAGCX_PATH — must point to the FlagCX install root containing
                      build/lib/libflagcx.so; if unset, FlagCX is disabled.
        SGLANG_USE_FLAGCX — optional explicit on/off switch (default: auto-
                             detect via FLAGCX_PATH).
    """

    def __init__(
        self,
        group: Union[ProcessGroup, StatelessProcessGroup],
        device: Union[str, torch.device],
    ):
        self.disabled = True
        self._comm: Optional[PyFlagcxCommunicator] = None

        if not is_flagcx_available():
            return

        import os
        use_flagcx_env = os.getenv("SGLANG_USE_FLAGCX", "1")
        if use_flagcx_env.strip() in {"0", "false", "False"}:
            return

        try:
            comm = PyFlagcxCommunicator(group=group, device=device)
            self.disabled = comm.disabled
            if not self.disabled:
                self._comm = comm
        except Exception as e:
            logger.warning(
                "FlagCXCommunicator init failed: %s. Falling back to PyTorch distributed.", e
            )

    # ------------------------------------------------------------------
    # Collective operations
    # ------------------------------------------------------------------

    def all_reduce(
        self, input_: torch.Tensor, op: ReduceOp = ReduceOp.SUM
    ) -> torch.Tensor:
        if self.disabled or self._comm is None:
            dist.all_reduce(input_, op=op)
            return input_
        out = self._comm.all_reduce(input_, op=op)
        return out if out is not None else input_

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Gather along `dim` from all ranks into a single tensor."""
        if self.disabled or self._comm is None:
            world_size = dist.get_world_size()
            output = torch.empty(
                (*input_.shape[:dim], input_.shape[dim] * world_size, *input_.shape[dim + 1:]),
                dtype=input_.dtype,
                device=input_.device,
            )
            dist.all_gather_into_tensor(output, input_)
            return output
        output = torch.empty(
            (*input_.shape[:dim], input_.shape[dim] * self._comm.world_size, *input_.shape[dim + 1:]),
            dtype=input_.dtype,
            device=input_.device,
        )
        self._comm.all_gather(output_tensor=output, input_tensor=input_)
        return output

    def reduce_scatter(
        self, input_: torch.Tensor, dim: int = -1, op: ReduceOp = ReduceOp.SUM
    ) -> torch.Tensor:
        """Reduce-scatter along `dim`."""
        if self.disabled or self._comm is None:
            world_size = dist.get_world_size()
            output = torch.empty(
                (*input_.shape[:dim], input_.shape[dim] // world_size, *input_.shape[dim + 1:]),
                dtype=input_.dtype,
                device=input_.device,
            )
            dist.reduce_scatter_tensor(output, input_, op=op)
            return output
        output = torch.empty(
            (*input_.shape[:dim], input_.shape[dim] // self._comm.world_size, *input_.shape[dim + 1:]),
            dtype=input_.dtype,
            device=input_.device,
        )
        self._comm.reduce_scatter(output_tensor=output, input_tensor=input_, op=op)
        return output

    def send(self, tensor: torch.Tensor, dst: int) -> None:
        if self.disabled or self._comm is None:
            dist.send(tensor, dst=dst)
            return
        self._comm.send(tensor, dst=dst)

    def recv(
        self,
        size: torch.Size,
        dtype: torch.dtype,
        src: int,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if device is None and self._comm is not None:
            device = self._comm.device
        tensor = torch.empty(size, dtype=dtype, device=device)
        if self.disabled or self._comm is None:
            dist.recv(tensor, src=src)
            return tensor
        self._comm.recv(tensor, src=src)
        return tensor

    def broadcast(self, input_: torch.Tensor, src: int) -> torch.Tensor:
        if self.disabled or self._comm is None:
            dist.broadcast(input_, src=src)
            return input_
        self._comm.broadcast(input_, src=src)
        return input_

    def group_start(self) -> None:
        if self._comm is not None and not self.disabled:
            self._comm.group_start()

    def group_end(self) -> None:
        if self._comm is not None and not self.disabled:
            self._comm.group_end()
