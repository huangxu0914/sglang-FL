# Copyright (c) 2025 BAAI. All rights reserved.
# Adapted from vllm_fl/distributed/device_communicators/flagcx.py
# (vllm-plugin-FL project) with vllm dependencies removed for sglang.
# Original: https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/distributed/device_communicators/pynccl.py

import ctypes
import logging
import os
import sys
from typing import List, Optional, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

from sglang.srt.distributed.utils import StatelessProcessGroup
from sglang.srt.utils.common import get_current_device_stream_fast

logger = logging.getLogger(__name__)


def is_flagcx_available() -> bool:
    """Return True if the FlagCX shared library is present at FLAGCX_PATH."""
    flagcx_path = os.getenv("FLAGCX_PATH")
    if not flagcx_path:
        return False
    lib_path = os.path.join(flagcx_path, "build/lib/libflagcx.so")
    return os.path.isfile(lib_path)


class PyFlagcxCommunicator:
    """Low-level wrapper around the FlagCX C library.

    This is a de-vllm port of vllm_fl's PyFlagcxCommunicator.
    vllm dependencies (StatelessProcessGroup, init_logger, current_stream)
    have been replaced with sglang equivalents.
    """

    def __init__(
        self,
        group: Union[ProcessGroup, StatelessProcessGroup],
        device: Union[str, torch.device],
        library_path: Optional[str] = None,
    ):
        if not isinstance(group, StatelessProcessGroup):
            assert dist.is_initialized()
            assert dist.get_backend(group) != dist.Backend.NCCL, (
                "PyFlagcxCommunicator should be attached to a non-NCCL group."
            )
            self.rank = dist.get_rank(group)
            self.world_size = dist.get_world_size(group)
        else:
            self.rank = group.rank
            self.world_size = group.world_size

        self.group = group

        # world_size == 1: no need to create communicator
        if self.world_size == 1:
            self.available = False
            self.disabled = True
            return

        try:
            _flagcx_path = os.getenv("FLAGCX_PATH")
            if _flagcx_path and os.path.isdir(_flagcx_path):
                sys.path.append(_flagcx_path)

            from plugin.interservice.flagcx_wrapper import (  # type: ignore[import]
                FLAGCXLibrary,
                buffer_type,
                flagcxComm_t,
                flagcxDataTypeEnum,
                flagcxUniqueId,
                flagcxRedOpTypeEnum,
            )

            self._buffer_type = buffer_type
            self._flagcxDataTypeEnum = flagcxDataTypeEnum
            self._flagcxRedOpTypeEnum = flagcxRedOpTypeEnum
            self._flagcxUniqueId = flagcxUniqueId

            if library_path is None:
                library_path = os.path.join(_flagcx_path, "build/lib/libflagcx.so")
            self.flagcx = FLAGCXLibrary(library_path)
        except Exception as e:
            logger.warning("FlagCX library load failed: %s. Disabling FlagCX.", e)
            self.available = False
            self.disabled = True
            return

        self.available = True
        self.disabled = False

        if self.rank == 0:
            self.unique_id = self.flagcx.flagcxGetUniqueId().contents
        else:
            self.unique_id = self._flagcxUniqueId()

        if not isinstance(group, StatelessProcessGroup):
            tensor = torch.ByteTensor(list(self.unique_id.internal))
            ranks = dist.get_process_group_ranks(group)
            dist.broadcast(tensor, src=ranks[0], group=group)
            byte_list = tensor.tolist()
            for i, byte in enumerate(byte_list):
                self.unique_id.internal[i] = byte
        else:
            self.unique_id = group.broadcast_obj(self.unique_id, src=0)

        if isinstance(device, str):
            device = torch.device(device)
        assert isinstance(device, torch.device)
        self.device = device

        with torch.cuda.device(device):
            self.comm = self.flagcx.flagcxCommInitRank(
                self.world_size, ctypes.byref(self.unique_id), self.rank
            )
            stream = get_current_device_stream_fast()
            data = torch.zeros(1, device=device)
            self.all_reduce(data)
            stream.synchronize()
            del data

    def _current_stream(self):
        return get_current_device_stream_fast()

    def all_reduce(
        self,
        in_tensor: torch.Tensor,
        out_tensor: Optional[torch.Tensor] = None,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ) -> Optional[torch.Tensor]:
        if self.disabled:
            return None
        assert in_tensor.device == self.device
        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)
        if stream is None:
            stream = self._current_stream()
        flagcx_stream = self.flagcx.adaptor_stream_copy(stream)
        self.flagcx.flagcxAllReduce(
            self._buffer_type(in_tensor.data_ptr()),
            self._buffer_type(out_tensor.data_ptr()),
            in_tensor.numel(),
            self._flagcxDataTypeEnum.from_torch(in_tensor.dtype),
            self._flagcxRedOpTypeEnum.from_torch(op),
            self.comm,
            flagcx_stream,
        )
        self.flagcx.adaptor_stream_free(flagcx_stream)
        return out_tensor

    def all_gather(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        stream=None,
    ):
        if self.disabled:
            return
        assert input_tensor.device == self.device
        if stream is None:
            stream = self._current_stream()
        flagcx_stream = self.flagcx.adaptor_stream_copy(stream)
        self.flagcx.flagcxAllGather(
            self._buffer_type(input_tensor.data_ptr()),
            self._buffer_type(output_tensor.data_ptr()),
            input_tensor.numel(),
            self._flagcxDataTypeEnum.from_torch(input_tensor.dtype),
            self.comm,
            flagcx_stream,
        )
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def all_gatherv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: List[int],
        stream=None,
    ):
        if self.disabled:
            return
        assert input_tensor.device == self.device
        if stream is None:
            stream = self._current_stream()
        assert output_tensor.shape[0] == sum(sizes)
        split_offset = 0
        flagcx_stream = self.flagcx.adaptor_stream_copy(stream)
        self.flagcx.flagcxGroupStart()
        for root, split_size in enumerate(sizes):
            dst_slice = output_tensor[split_offset : split_offset + split_size]
            self.flagcx.flagcxBroadcast(
                self._buffer_type(input_tensor.data_ptr()),
                self._buffer_type(dst_slice.data_ptr()),
                dst_slice.numel(),
                self._flagcxDataTypeEnum.from_torch(input_tensor.dtype),
                root,
                self.comm,
                flagcx_stream,
            )
            split_offset += split_size
        self.flagcx.flagcxGroupEnd()
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def reduce_scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return
        assert input_tensor.device == self.device
        if stream is None:
            stream = self._current_stream()
        flagcx_stream = self.flagcx.adaptor_stream_copy(stream)
        self.flagcx.flagcxReduceScatter(
            self._buffer_type(input_tensor.data_ptr()),
            self._buffer_type(output_tensor.data_ptr()),
            output_tensor.numel(),
            self._flagcxDataTypeEnum.from_torch(input_tensor.dtype),
            self._flagcxRedOpTypeEnum.from_torch(op),
            self.comm,
            flagcx_stream,
        )
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def reduce_scatterv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: List[int],
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return
        assert input_tensor.device == self.device
        if stream is None:
            stream = self._current_stream()
        split_offset = 0
        flagcx_stream = self.flagcx.adaptor_stream_copy(stream)
        self.flagcx.flagcxGroupStart()
        for root, split_size in enumerate(sizes):
            chunk = input_tensor[split_offset : split_offset + split_size, ...]
            self.flagcx.flagcxReduce(
                self._buffer_type(chunk.data_ptr()),
                self._buffer_type(output_tensor.data_ptr()),
                chunk.numel(),
                self._flagcxDataTypeEnum.from_torch(input_tensor.dtype),
                self._flagcxRedOpTypeEnum.from_torch(op),
                root,
                self.comm,
                flagcx_stream,
            )
            split_offset += split_size
        self.flagcx.flagcxGroupEnd()
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def send(self, tensor: torch.Tensor, dst: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device
        if stream is None:
            stream = self._current_stream()
        flagcx_stream = self.flagcx.adaptor_stream_copy(stream)
        self.flagcx.flagcxSend(
            self._buffer_type(tensor.data_ptr()),
            tensor.numel(),
            self._flagcxDataTypeEnum.from_torch(tensor.dtype),
            dst,
            self.comm,
            flagcx_stream,
        )
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def recv(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device
        if stream is None:
            stream = self._current_stream()
        flagcx_stream = self.flagcx.adaptor_stream_copy(stream)
        self.flagcx.flagcxRecv(
            self._buffer_type(tensor.data_ptr()),
            tensor.numel(),
            self._flagcxDataTypeEnum.from_torch(tensor.dtype),
            src,
            self.comm,
            flagcx_stream,
        )
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def broadcast(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device
        if stream is None:
            stream = self._current_stream()
        if src == self.rank:
            sendbuff = self._buffer_type(tensor.data_ptr())
            recvbuff = self._buffer_type(tensor.data_ptr())
        else:
            sendbuff = self._buffer_type()
            recvbuff = self._buffer_type(tensor.data_ptr())
        flagcx_stream = self.flagcx.adaptor_stream_copy(stream)
        self.flagcx.flagcxBroadcast(
            sendbuff,
            recvbuff,
            tensor.numel(),
            self._flagcxDataTypeEnum.from_torch(tensor.dtype),
            src,
            self.comm,
            flagcx_stream,
        )
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def group_start(self):
        self.flagcx.flagcxGroupStart()

    def group_end(self):
        self.flagcx.flagcxGroupEnd()
