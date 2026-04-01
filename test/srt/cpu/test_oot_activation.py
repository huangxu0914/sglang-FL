import unittest

import torch

from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.oot_dispatch.backends.flaggems.flaggems import FlagGemsBackend
from sglang.srt.oot_dispatch.backends.reference.reference import ReferenceBackend
from sglang.srt.oot_dispatch.backends.vendor.cuda.cuda import CudaBackend
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


class TestOOTActivation(unittest.TestCase):
    def setUp(self) -> None:
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def test_reference_silu_and_mul_matches_native(self):
        op = SiluAndMul()
        backend = ReferenceBackend()
        x = torch.randn(4, 128, dtype=torch.float32)

        out = backend.silu_and_mul(op, x)
        ref = op.forward_native(x)
        torch.testing.assert_close(out, ref)

    def test_flaggems_silu_and_mul_matches_native(self):
        backend = FlagGemsBackend()
        if not backend.is_available():
            print("[OOT TEST][SKIP] flag_gems backend unavailable: skip flaggems silu_and_mul test")
            self.skipTest("flag_gems is not available")
        if not torch.cuda.is_available():
            print("[OOT TEST][SKIP] CUDA unavailable: skip flaggems silu_and_mul GPU test")
            self.skipTest("CUDA is required for flaggems silu_and_mul test")

        op = SiluAndMul().to("cuda")
        x = torch.randn(4, 128, dtype=torch.float16, device="cuda")

        out = backend.silu_and_mul(op, x)
        ref = op.forward_native(x)
        torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)

    def test_vendor_cuda_silu_and_mul_matches_native(self):
        backend = CudaBackend()
        if not backend.is_available():
            print("[OOT TEST][SKIP] CUDA vendor backend unavailable: skip vendor silu_and_mul test")
            self.skipTest("CUDA vendor backend is not available")

        op = SiluAndMul().to("cuda")
        x = torch.randn(4, 128, dtype=torch.float16, device="cuda")

        out = backend.silu_and_mul(op, x)
        ref = op.forward_native(x)
        torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
