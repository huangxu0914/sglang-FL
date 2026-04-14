# Copyright (c) 2025 BAAI. All rights reserved.
# FlagCX communicator adapter for sglang's GroupCoordinator.
# Provides the same method surface as PyNcclCommunicator so it can be slotted
# into the existing all_reduce / send / recv dispatch in parallel_state.py.

import logging
from contextlib import contextmanager
from typing import List, Optional, Union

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

    Thin wrapper around PyFlagcxCommunicator that exposes the same interface
    used by PyNcclCommunicator in parallel_state.py.

    Design principle (per plan Phase 6b):
      - This class only executes FlagCX communication calls.
      - Selection/fallback decisions belong to GroupCoordinator.
      - When disabled, methods fall back to torch.distributed so that
        GroupCoordinator callers that don't check disabled themselves still
        work correctly.

    Controlled by:
        FLAGCX_PATH        — must point to the FlagCX install root containing
                             build/lib/libflagcx.so; if unset, FlagCX is
                             disabled.
        SGLANG_USE_FLAGCX  — optional explicit on/off switch (default: auto-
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
    # State management (graph capture support)
    # ------------------------------------------------------------------

    @contextmanager
    def change_state(
        self,
        enable: Optional[bool] = None,
        stream: Optional[torch.cuda.Stream] = None,
    ):
        """Context manager to temporarily change communicator state.

        Mirrors PyNcclCommunicator.change_state() so GroupCoordinator can
        treat FlagCX and PyNccl symmetrically in graph_capture().

        Args:
            enable: if None, defaults to not self.disabled (keep current).
            stream: if provided, forward to the inner PyFlagcxCommunicator
                    so it uses this stream for all operations inside the
                    context.
        """
        if enable is None:
            enable = not self.disabled

        old_disabled = self.disabled
        self.disabled = not enable

        if self._comm is not None and stream is not None:
            inner_ctx = self._comm.change_state(enable=enable, stream=stream)
        else:
            from contextlib import nullcontext
            inner_ctx = nullcontext()

        try:
            with inner_ctx:
                yield
        finally:
            self.disabled = old_disabled

    # ------------------------------------------------------------------
    # Collective operations
    # ------------------------------------------------------------------

    def all_reduce(
        self, input_: torch.Tensor, op: ReduceOp = ReduceOp.SUM
    ) -> torch.Tensor:
        """In-place all-reduce."""
        if self.disabled or self._comm is None:
            dist.all_reduce(input_, op=op)
            return input_
        self._comm.all_reduce(input_, op=op)
        return input_

    def outplace_all_reduce(
        self,
        in_tensor: torch.Tensor,
        out_tensor: Optional[torch.Tensor] = None,
        op: ReduceOp = ReduceOp.SUM,
    ) -> Optional[torch.Tensor]:
        """Out-of-place all-reduce (separate send/recv buffers)."""
        if self.disabled or self._comm is None:
            if out_tensor is None:
                out_tensor = torch.empty_like(in_tensor)
            out_tensor.copy_(in_tensor)
            dist.all_reduce(out_tensor, op=op)
            return out_tensor
        return self._comm.outplace_all_reduce(in_tensor, out_tensor=out_tensor, op=op)

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Gather along *dim* from all ranks into a single tensor."""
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

    def all_gather_into_tensor(
        self, output: torch.Tensor, input: torch.Tensor
    ) -> None:
        """all_gather_into_tensor (in-place into pre-allocated output)."""
        if self.disabled or self._comm is None:
            dist.all_gather_into_tensor(output, input)
            return
        self._comm.all_gather(output_tensor=output, input_tensor=input)

    def cp_all_gather_into_tensor(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        stream=None,
        sizes: Optional[List[int]] = None,
    ) -> None:
        """Non-blocking all-gather for context parallelism.

        Mirrors PyNcclCommunicator.cp_all_gather_into_tensor().
        """
        if self.disabled or self._comm is None:
            dist.all_gather_into_tensor(output_tensor, input_tensor)
            return
        self._comm.cp_all_gather_into_tensor(
            output_tensor, input_tensor, stream=stream, sizes=sizes
        )

    def all_gatherv(
        self,
        input_: torch.Tensor,
        output_tensor: torch.Tensor,
        sizes: List[int],
    ) -> None:
        """All-gather with varying sizes per rank."""
        if self.disabled or self._comm is None:
            dist.all_gather_into_tensor(output_tensor, input_)
            return
        self._comm.all_gatherv(
            output_tensor=output_tensor,
            input_tensor=input_,
            sizes=sizes,
        )

    def reduce_scatter(
        self, input_: torch.Tensor, dim: int = -1, op: ReduceOp = ReduceOp.SUM
    ) -> torch.Tensor:
        """Reduce-scatter along *dim*."""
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

    def reduce_scatter_tensor(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
    ) -> None:
        """reduce_scatter_tensor (in-place into pre-allocated output)."""
        if self.disabled or self._comm is None:
            dist.reduce_scatter_tensor(output, input, op=op)
            return
        self._comm.reduce_scatter(output_tensor=output, input_tensor=input, op=op)

    def reduce_scatterv(
        self,
        output: torch.Tensor,
        input_: torch.Tensor,
        sizes: List[int],
        op: ReduceOp = ReduceOp.SUM,
    ) -> None:
        """Reduce-scatter with varying sizes per rank."""
        if self.disabled or self._comm is None:
            dist.reduce_scatter_tensor(output, input_, op=op)
            return
        self._comm.reduce_scatterv(
            output_tensor=output,
            input_tensor=input_,
            sizes=sizes,
            op=op,
        )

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
