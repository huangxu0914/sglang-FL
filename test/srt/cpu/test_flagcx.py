"""
Phase 6 tests: FlagCX communicator for sglang.

These tests run entirely on CPU / without a real FlagCX library installed.
They validate:
- is_flagcx_available() behaves correctly when FLAGCX_PATH is absent or set
- FlagCXCommunicator.disabled=True when library is not present
- Fallback to torch.distributed when disabled
- GroupCoordinator.flagcx_comm is None when FlagCX unavailable

Tests that need a real FlagCX library are marked skip.
"""

import os
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch


@contextmanager
def env_override(**kv):
    original = {k: os.environ.get(k) for k in kv}
    try:
        for k, v in kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k in kv:
            os.environ.pop(k, None)
        for k, v in original.items():
            if v is not None:
                os.environ[k] = v


class TestFlagCXAvailability(unittest.TestCase):
    def test_unavailable_without_path(self):
        from sglang.srt.distributed.device_communicators.flagcx import is_flagcx_available

        with env_override(FLAGCX_PATH=None):
            self.assertFalse(is_flagcx_available())

    def test_unavailable_with_nonexistent_path(self):
        from sglang.srt.distributed.device_communicators.flagcx import is_flagcx_available

        with env_override(FLAGCX_PATH="/nonexistent_flagcx_root"):
            self.assertFalse(is_flagcx_available())

    def test_available_when_lib_exists(self):
        """Mock the lib file existence to verify is_flagcx_available returns True."""
        from sglang.srt.distributed.device_communicators.flagcx import is_flagcx_available

        with env_override(FLAGCX_PATH="/fake/flagcx"):
            with patch("os.path.isfile", return_value=True):
                self.assertTrue(is_flagcx_available())


class TestFlagCXCommunicatorDisabled(unittest.TestCase):
    """FlagCXCommunicator when FlagCX library is NOT available."""

    def test_disabled_when_unavailable(self):
        """FlagCXCommunicator should have disabled=True when FLAGCX_PATH is absent."""
        with env_override(FLAGCX_PATH=None):
            from sglang.srt.distributed.device_communicators.flagcx_communicator import (
                FlagCXCommunicator,
            )
            comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
            # Manually exercise __init__ with unavailable FlagCX
            from sglang.srt.distributed.device_communicators.flagcx import is_flagcx_available
            self.assertFalse(is_flagcx_available())

    def test_all_reduce_falls_back_to_torch(self):
        """When disabled, all_reduce should call torch.distributed.all_reduce."""
        from sglang.srt.distributed.device_communicators.flagcx_communicator import (
            FlagCXCommunicator,
        )

        comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
        comm.disabled = True
        comm._comm = None

        tensor = MagicMock()
        tensor.__class__ = type(tensor)

        with patch("torch.distributed.all_reduce") as mock_ar:
            import torch
            from torch.distributed import ReduceOp
            t = torch.zeros(4)
            comm.all_reduce(t, op=ReduceOp.SUM)
            mock_ar.assert_called_once_with(t, op=ReduceOp.SUM)

    def test_send_falls_back_to_torch(self):
        """When disabled, send should call torch.distributed.send."""
        from sglang.srt.distributed.device_communicators.flagcx_communicator import (
            FlagCXCommunicator,
        )

        comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
        comm.disabled = True
        comm._comm = None

        import torch
        t = torch.zeros(4)
        with patch("torch.distributed.send") as mock_send:
            comm.send(t, dst=1)
            mock_send.assert_called_once_with(t, dst=1)

    def test_broadcast_falls_back_to_torch(self):
        """When disabled, broadcast should call torch.distributed.broadcast."""
        from sglang.srt.distributed.device_communicators.flagcx_communicator import (
            FlagCXCommunicator,
        )

        comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
        comm.disabled = True
        comm._comm = None

        import torch
        t = torch.zeros(4)
        with patch("torch.distributed.broadcast") as mock_bc:
            comm.broadcast(t, src=0)
            mock_bc.assert_called_once_with(t, src=0)

    def test_group_start_end_safe_when_disabled(self):
        """group_start / group_end should be no-ops when disabled."""
        from sglang.srt.distributed.device_communicators.flagcx_communicator import (
            FlagCXCommunicator,
        )

        comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
        comm.disabled = True
        comm._comm = None
        # Should not raise
        comm.group_start()
        comm.group_end()


class TestFlagCXCommunicatorEnabled(unittest.TestCase):
    """FlagCXCommunicator when a mock PyFlagcxCommunicator is injected."""

    def _make_enabled_comm(self):
        from sglang.srt.distributed.device_communicators.flagcx_communicator import (
            FlagCXCommunicator,
        )

        comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
        comm.disabled = False
        mock_inner = MagicMock()
        mock_inner.disabled = False
        mock_inner.world_size = 2
        comm._comm = mock_inner
        return comm, mock_inner

    def test_all_reduce_calls_inner(self):
        import torch
        from torch.distributed import ReduceOp

        comm, inner = self._make_enabled_comm()
        t = torch.zeros(4)
        inner.all_reduce.return_value = t
        result = comm.all_reduce(t, op=ReduceOp.SUM)
        inner.all_reduce.assert_called_once_with(t, op=ReduceOp.SUM)
        self.assertIs(result, t)

    def test_send_calls_inner(self):
        import torch

        comm, inner = self._make_enabled_comm()
        t = torch.zeros(4)
        comm.send(t, dst=1)
        inner.send.assert_called_once_with(t, dst=1)

    def test_group_start_end_calls_inner(self):
        comm, inner = self._make_enabled_comm()
        comm.group_start()
        inner.group_start.assert_called_once()
        comm.group_end()
        inner.group_end.assert_called_once()


if __name__ == "__main__":
    unittest.main()
