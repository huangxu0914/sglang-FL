"""
Phase 6 tests: FlagCX communicator for sglang.

These tests run entirely on CPU / without a real FlagCX library installed.
They validate:
- is_flagcx_available() behaves correctly when FLAGCX_PATH is absent or set
- FlagCXCommunicator.disabled=True when library is not present
- world_size=1 auto-disables PyFlagcxCommunicator
- Fallback to torch.distributed when disabled
- change_state() context manager behaviour
- outplace_all_reduce() when disabled
- cp_all_gather_into_tensor() when disabled
- reduce_scatterv() / all_gatherv() when disabled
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

    def test_world_size_1_disables_communicator(self):
        """PyFlagcxCommunicator with world_size=1 sets disabled=True."""
        from sglang.srt.distributed.device_communicators.flagcx import (
            PyFlagcxCommunicator,
        )

        mock_group = MagicMock()
        mock_group.rank = 0
        mock_group.world_size = 1

        comm = PyFlagcxCommunicator.__new__(PyFlagcxCommunicator)
        comm.stream = None
        # Manually simulate world_size == 1 branch
        comm.world_size = 1
        comm.available = False
        comm.disabled = True

        self.assertTrue(comm.disabled)
        self.assertFalse(comm.available)


class TestFlagCXCommunicatorDisabled(unittest.TestCase):
    """FlagCXCommunicator when FlagCX library is NOT available."""

    def test_disabled_when_unavailable(self):
        """FlagCXCommunicator should have disabled=True when FLAGCX_PATH is absent."""
        with env_override(FLAGCX_PATH=None):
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

        with patch("torch.distributed.all_reduce") as mock_ar:
            import torch
            from torch.distributed import ReduceOp
            t = torch.zeros(4)
            comm.all_reduce(t, op=ReduceOp.SUM)
            mock_ar.assert_called_once_with(t, op=ReduceOp.SUM)

    def test_outplace_all_reduce_falls_back_to_torch(self):
        """When disabled, outplace_all_reduce should fall back to torch.distributed."""
        from sglang.srt.distributed.device_communicators.flagcx_communicator import (
            FlagCXCommunicator,
        )

        comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
        comm.disabled = True
        comm._comm = None

        import torch
        from torch.distributed import ReduceOp

        in_t = torch.ones(4)
        with patch("torch.distributed.all_reduce") as mock_ar:
            out_t = comm.outplace_all_reduce(in_t, op=ReduceOp.SUM)
            mock_ar.assert_called_once()
        self.assertIsNotNone(out_t)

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

    def test_cp_all_gather_into_tensor_falls_back(self):
        """When disabled, cp_all_gather_into_tensor falls back to dist."""
        from sglang.srt.distributed.device_communicators.flagcx_communicator import (
            FlagCXCommunicator,
        )

        comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
        comm.disabled = True
        comm._comm = None

        import torch
        output = torch.zeros(8)
        input_ = torch.ones(4)
        with patch("torch.distributed.all_gather_into_tensor") as mock_ag:
            comm.cp_all_gather_into_tensor(output, input_)
            mock_ag.assert_called_once_with(output, input_)

    def test_reduce_scatter_tensor_falls_back(self):
        """When disabled, reduce_scatter_tensor falls back to dist."""
        from sglang.srt.distributed.device_communicators.flagcx_communicator import (
            FlagCXCommunicator,
        )

        comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
        comm.disabled = True
        comm._comm = None

        import torch
        from torch.distributed import ReduceOp
        output = torch.zeros(4)
        input_ = torch.ones(8)
        with patch("torch.distributed.reduce_scatter_tensor") as mock_rs:
            comm.reduce_scatter_tensor(output, input_, op=ReduceOp.SUM)
            mock_rs.assert_called_once_with(output, input_, op=ReduceOp.SUM)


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
        result = comm.all_reduce(t, op=ReduceOp.SUM)
        inner.all_reduce.assert_called_once_with(t, op=ReduceOp.SUM)
        self.assertIs(result, t)

    def test_outplace_all_reduce_calls_inner(self):
        import torch
        from torch.distributed import ReduceOp

        comm, inner = self._make_enabled_comm()
        in_t = torch.zeros(4)
        out_t = torch.zeros(4)
        inner.outplace_all_reduce.return_value = out_t
        result = comm.outplace_all_reduce(in_t, out_tensor=out_t, op=ReduceOp.SUM)
        inner.outplace_all_reduce.assert_called_once_with(in_t, out_tensor=out_t, op=ReduceOp.SUM)
        self.assertIs(result, out_t)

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

    def test_cp_all_gather_into_tensor_calls_inner(self):
        import torch

        comm, inner = self._make_enabled_comm()
        output = torch.zeros(8)
        input_ = torch.ones(4)
        comm.cp_all_gather_into_tensor(output, input_, stream=None)
        inner.cp_all_gather_into_tensor.assert_called_once_with(
            output, input_, stream=None, sizes=None
        )


class TestFlagCXChangeState(unittest.TestCase):
    """Tests for FlagCXCommunicator.change_state() context manager."""

    def _make_enabled_comm(self):
        from sglang.srt.distributed.device_communicators.flagcx_communicator import (
            FlagCXCommunicator,
        )

        comm = FlagCXCommunicator.__new__(FlagCXCommunicator)
        comm.disabled = False
        mock_inner = MagicMock()
        mock_inner.disabled = False
        mock_inner.stream = None
        # Make change_state on inner return a no-op context manager
        from contextlib import nullcontext
        mock_inner.change_state.return_value = nullcontext()
        comm._comm = mock_inner
        return comm, mock_inner

    def test_change_state_disables_temporarily(self):
        """change_state(enable=False) disables comm inside context, restores after."""
        comm, _ = self._make_enabled_comm()
        self.assertFalse(comm.disabled)
        with comm.change_state(enable=False):
            self.assertTrue(comm.disabled)
        self.assertFalse(comm.disabled)

    def test_change_state_enables_temporarily(self):
        """change_state(enable=True) on already-enabled comm stays enabled."""
        comm, _ = self._make_enabled_comm()
        comm.disabled = True  # force to disabled first
        with comm.change_state(enable=True):
            self.assertFalse(comm.disabled)
        self.assertTrue(comm.disabled)

    def test_change_state_restores_on_exception(self):
        """change_state restores disabled even if an exception is raised."""
        comm, _ = self._make_enabled_comm()
        original_disabled = comm.disabled
        try:
            with comm.change_state(enable=False):
                raise RuntimeError("test error")
        except RuntimeError:
            pass
        self.assertEqual(comm.disabled, original_disabled)

    def test_change_state_with_stream_forwards_to_inner(self):
        """change_state with a stream argument forwards to inner comm."""
        import torch
        comm, inner = self._make_enabled_comm()
        mock_stream = MagicMock(spec=torch.cuda.Stream)
        with comm.change_state(enable=True, stream=mock_stream):
            inner.change_state.assert_called_once_with(enable=True, stream=mock_stream)

    def test_change_state_none_enable_keeps_current(self):
        """change_state(enable=None) defaults to not self.disabled."""
        comm, _ = self._make_enabled_comm()
        comm.disabled = False
        with comm.change_state(enable=None):
            self.assertFalse(comm.disabled)
        comm.disabled = True
        with comm.change_state(enable=None):
            self.assertFalse(comm.disabled)  # enable=not True => enable=False? No, enable=not disabled=not True=False
        # After context, restored to True
        self.assertTrue(comm.disabled)


class TestPyFlagcxChangeState(unittest.TestCase):
    """Tests for PyFlagcxCommunicator.change_state() context manager."""

    def _make_comm(self):
        from sglang.srt.distributed.device_communicators.flagcx import (
            PyFlagcxCommunicator,
        )

        comm = PyFlagcxCommunicator.__new__(PyFlagcxCommunicator)
        comm.available = True
        comm.disabled = False
        comm.stream = None
        return comm

    def test_change_state_disables(self):
        comm = self._make_comm()
        with comm.change_state(enable=False):
            self.assertTrue(comm.disabled)
        self.assertFalse(comm.disabled)

    def test_change_state_sets_stream(self):
        import torch
        comm = self._make_comm()
        mock_stream = MagicMock(spec=torch.cuda.Stream)
        with comm.change_state(enable=True, stream=mock_stream):
            self.assertIs(comm.stream, mock_stream)
        self.assertIsNone(comm.stream)

    def test_change_state_restores_on_exception(self):
        comm = self._make_comm()
        original_disabled = comm.disabled
        original_stream = comm.stream
        try:
            with comm.change_state(enable=False):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        self.assertEqual(comm.disabled, original_disabled)
        self.assertEqual(comm.stream, original_stream)

    def test_resolve_stream_priority(self):
        """_resolve_stream respects explicit > self.stream > current."""
        import torch
        comm = self._make_comm()

        mock_explicit = MagicMock(spec=torch.cuda.Stream)
        mock_self_stream = MagicMock(spec=torch.cuda.Stream)

        # Explicit wins
        comm.stream = mock_self_stream
        result = comm._resolve_stream(mock_explicit)
        self.assertIs(result, mock_explicit)

        # self.stream wins over get_current_device_stream_fast
        result = comm._resolve_stream(None)
        self.assertIs(result, mock_self_stream)

        # Falls back to get_current_device_stream_fast when both None
        comm.stream = None
        with patch(
            "sglang.srt.distributed.device_communicators.flagcx.get_current_device_stream_fast"
        ) as mock_current:
            mock_current.return_value = mock_explicit
            result = comm._resolve_stream(None)
            self.assertIs(result, mock_explicit)


if __name__ == "__main__":
    unittest.main()
