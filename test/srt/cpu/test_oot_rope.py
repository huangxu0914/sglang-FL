import unittest

import torch

from sglang.srt.layers.rotary_embedding import RotaryEmbedding
from sglang.srt.oot_dispatch.backends.flaggems.flaggems import FlagGemsBackend
from sglang.srt.oot_dispatch.backends.reference.reference import ReferenceBackend
from sglang.srt.oot_dispatch.backends.vendor.cuda.cuda import CudaBackend
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


class TestOOTRotaryEmbedding(unittest.TestCase):
    def setUp(self) -> None:
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def test_reference_rotary_matches_native(self):
        op, positions, query, key = self._build_cpu_case()
        backend = ReferenceBackend()

        out_q, out_k = backend.rotary_embedding(op, positions, query, key)
        ref_q, ref_k = op.forward_native(positions, query, key)
        torch.testing.assert_close(out_q, ref_q)
        torch.testing.assert_close(out_k, ref_k)

    def test_flaggems_rotary_matches_native(self):
        backend = FlagGemsBackend()
        if not backend.is_available():
            print("[OOT TEST][SKIP] flag_gems backend unavailable: skip flaggems rotary_embedding test")
            self.skipTest("flag_gems is not available")
        if not torch.cuda.is_available():
            print("[OOT TEST][SKIP] CUDA unavailable: skip flaggems rotary_embedding GPU test")
            self.skipTest("CUDA is required for flaggems rotary_embedding test")

        op = RotaryEmbedding(
            head_size=64,
            rotary_dim=64,
            max_position_embeddings=32,
            base=10000,
            is_neox_style=True,
            dtype=torch.float16,
        ).to("cuda")
        positions = torch.arange(0, 8, dtype=torch.long, device="cuda")
        query = torch.randn(8, 2, 64, dtype=torch.float16, device="cuda")
        key = torch.randn(8, 2, 64, dtype=torch.float16, device="cuda")

        out_q, out_k = backend.rotary_embedding(op, positions, query.clone(), key.clone())
        ref_q, ref_k = op.forward_native(positions, query, key)
        torch.testing.assert_close(out_q, ref_q, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(out_k, ref_k, atol=1e-3, rtol=1e-3)

    def test_vendor_cuda_rotary_matches_native(self):
        backend = CudaBackend()
        if not backend.is_available():
            print("[OOT TEST][SKIP] CUDA vendor backend unavailable: skip vendor rotary_embedding test")
            self.skipTest("CUDA vendor backend is not available")

        op = RotaryEmbedding(
            head_size=64,
            rotary_dim=64,
            max_position_embeddings=32,
            base=10000,
            is_neox_style=True,
            dtype=torch.float16,
        ).to("cuda")
        positions = torch.arange(0, 8, dtype=torch.long, device="cuda")
        query = torch.randn(8, 2, 64, dtype=torch.float16, device="cuda")
        key = torch.randn(8, 2, 64, dtype=torch.float16, device="cuda")

        out_q, out_k = backend.rotary_embedding(
            op, positions, query.clone(), key.clone()
        )
        ref_q, ref_k = op.forward_native(positions, query, key)
        torch.testing.assert_close(out_q, ref_q, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(out_k, ref_k, atol=1e-3, rtol=1e-3)

    def _build_cpu_case(self):
        op = RotaryEmbedding(
            head_size=64,
            rotary_dim=64,
            max_position_embeddings=32,
            base=10000,
            is_neox_style=True,
            dtype=torch.float32,
        )
        positions = torch.arange(0, 8, dtype=torch.long)
        query = torch.randn(8, 2, 64, dtype=torch.float32)
        key = torch.randn(8, 2, 64, dtype=torch.float32)
        return op, positions, query, key


if __name__ == "__main__":
    unittest.main()
