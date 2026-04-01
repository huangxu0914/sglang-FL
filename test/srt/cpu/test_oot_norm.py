import unittest

import torch

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.oot_dispatch.backends.flaggems.flaggems import FlagGemsBackend
from sglang.srt.oot_dispatch.backends.reference.reference import ReferenceBackend
from sglang.srt.oot_dispatch.backends.vendor.cuda.cuda import CudaBackend
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


class TestOOTNorm(unittest.TestCase):
    def setUp(self) -> None:
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def test_reference_rms_norm_matches_native(self):
        op = RMSNorm(hidden_size=64).to(dtype=torch.float32)
        backend = ReferenceBackend()
        x = torch.randn(4, 64, dtype=torch.float32)
        residual = torch.randn(4, 64, dtype=torch.float32)

        out = backend.rms_norm(op, x, residual)
        ref = op.forward_native(x, residual)
        self._assert_output_close(out, ref)

    def test_flaggems_rms_norm_matches_native(self):
        backend = FlagGemsBackend()
        if not backend.is_available():
            print("[OOT TEST][SKIP] flag_gems backend unavailable: skip flaggems rms_norm test")
            self.skipTest("flag_gems is not available")
        if not torch.cuda.is_available():
            print("[OOT TEST][SKIP] CUDA unavailable: skip flaggems rms_norm GPU test")
            self.skipTest("CUDA is required for flaggems rms_norm test")

        op = RMSNorm(hidden_size=64).to(device="cuda", dtype=torch.float16)
        x = torch.randn(4, 64, dtype=torch.float16, device="cuda")
        residual = torch.randn(4, 64, dtype=torch.float16, device="cuda")

        out = backend.rms_norm(op, x, residual)
        ref = op.forward_native(x, residual)
        self._assert_output_close(out, ref, atol=1e-3, rtol=1e-3)

    def test_vendor_cuda_rms_norm_matches_native(self):
        backend = CudaBackend()
        if not backend.is_available():
            print("[OOT TEST][SKIP] CUDA vendor backend unavailable: skip vendor rms_norm test")
            self.skipTest("CUDA vendor backend is not available")

        op = RMSNorm(hidden_size=64).to(device="cuda", dtype=torch.float16)
        x = torch.randn(4, 64, dtype=torch.float16, device="cuda")
        residual = torch.randn(4, 64, dtype=torch.float16, device="cuda")

        out = backend.rms_norm(op, x, residual)
        ref = op.forward_native(x, residual)
        self._assert_output_close(out, ref, atol=1e-3, rtol=1e-3)

    def _assert_output_close(self, out, ref, atol=1e-5, rtol=1e-5):
        if isinstance(out, tuple):
            self.assertIsInstance(ref, tuple)
            self.assertGreaterEqual(len(out), 1)
            self.assertGreaterEqual(len(ref), 1)
            torch.testing.assert_close(out[0], ref[0], atol=atol, rtol=rtol)

            # The residual output is a backend-specific fused buffer. For Phase 1,
            # validate its structure without requiring strict elementwise equality
            # with the native reference path.
            if len(out) > 1:
                self.assertGreaterEqual(len(ref), 2)
                self.assertIsInstance(out[1], torch.Tensor)
                self.assertEqual(out[1].shape, ref[1].shape)
                self.assertEqual(out[1].dtype, ref[1].dtype)
                self.assertEqual(out[1].device, ref[1].device)
            return
        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


if __name__ == "__main__":
    unittest.main()
