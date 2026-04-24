"""
Phase 4 tests: OOT dispatch for FLA ops and gelu_and_mul.

覆盖场景:
- gelu_and_mul: reference backend (none/tanh), flaggems backend (skip if unavailable),
  call_op 透传
- chunk_gated_delta_rule: registry has impl, reference backend smoke, OOT on/off,
  whitelist/blacklist
- fused_recurrent_gated_delta_rule: registry has impl, reference backend smoke,
  OOT on/off
"""

import os
import unittest
from contextlib import contextmanager

import torch

from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


@contextmanager
def oot_env(**env_updates):
    keys = [
        "SGLANG_OOT_ENABLED",
        "SGLANG_OOT_WHITELIST",
        "SGLANG_OOT_BLACKLIST",
    ]
    original = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k, None)
        for k, v in env_updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k in keys:
            os.environ.pop(k, None)
        for k, v in original.items():
            if v is not None:
                os.environ[k] = v


class TestOOTGeluAndMul(unittest.TestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def _make_input(self, d=32, dtype=torch.float32, device="cpu"):
        return torch.randn(4, d * 2, dtype=dtype, device=device)

    def test_reference_gelu_and_mul_no_approx(self):
        from sglang.srt.oot_dispatch.backends.reference.reference import ReferenceBackend
        from sglang.srt.layers.activation import GeluAndMul

        op = GeluAndMul(approximate="none")
        backend = ReferenceBackend()
        x = self._make_input()
        out = backend.gelu_and_mul(op, x)
        import torch.nn.functional as F
        d = x.shape[-1] // 2
        ref = F.gelu(x[..., :d], approximate="none") * x[..., d:]
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    def test_reference_gelu_and_mul_tanh(self):
        from sglang.srt.oot_dispatch.backends.reference.reference import ReferenceBackend
        from sglang.srt.layers.activation import GeluAndMul

        op = GeluAndMul(approximate="tanh")
        backend = ReferenceBackend()
        x = self._make_input()
        out = backend.gelu_and_mul(op, x)
        import torch.nn.functional as F
        d = x.shape[-1] // 2
        ref = F.gelu(x[..., :d], approximate="tanh") * x[..., d:]
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    def test_flaggems_gelu_and_mul(self):
        from sglang.srt.oot_dispatch.backends.flaggems.flaggems import FlagGemsBackend
        from sglang.srt.layers.activation import GeluAndMul

        backend = FlagGemsBackend()
        if not backend.is_available():
            self.skipTest("flag_gems is not available")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for flaggems gelu_and_mul test")

        op = GeluAndMul(approximate="none").to(device="cuda", dtype=torch.float16)
        x = self._make_input(dtype=torch.float16, device="cuda")
        out = backend.gelu_and_mul(op, x)
        self.assertEqual(out.shape, (4, 32))
        self.assertEqual(out.dtype, torch.float16)

    def test_call_op_gelu_and_mul(self):
        from sglang.srt.oot_dispatch import call_op, reset_default_manager
        from sglang.srt.oot_dispatch.policy import SelectionPolicy, set_global_policy, reset_global_policy
        from sglang.srt.layers.activation import GeluAndMul

        reset_default_manager()
        reset_global_policy()
        policy = SelectionPolicy.create(prefer=["reference"], strict=False, per_op_order={}, deny_vendors=None, allow_vendors=None)
        set_global_policy(policy)
        try:
            op = GeluAndMul(approximate="none")
            x = self._make_input()
            out = call_op("gelu_and_mul", op, x)
            self.assertIsInstance(out, torch.Tensor)
            self.assertEqual(out.shape, (4, 32))
        finally:
            reset_default_manager()
            reset_global_policy()

    def test_registry_has_gelu_and_mul(self):
        from sglang.srt.oot_dispatch import get_default_manager, reset_default_manager

        reset_default_manager()
        m = get_default_manager()
        m.ensure_initialized()
        snap = m.registry.snapshot()
        impls = snap.impls_by_op.get("gelu_and_mul", [])
        self.assertGreater(len(impls), 0, "gelu_and_mul should have at least one impl")
        available = [i for i in impls if i.is_available()]
        self.assertGreater(len(available), 0, "gelu_and_mul should have at least one available impl")
        reset_default_manager()


class TestOOTChunkGatedDeltaRule(unittest.TestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def test_registry_has_chunk_gdr(self):
        from sglang.srt.oot_dispatch import get_default_manager, reset_default_manager

        reset_default_manager()
        m = get_default_manager()
        m.ensure_initialized()
        snap = m.registry.snapshot()
        impls = snap.impls_by_op.get("chunk_gated_delta_rule", [])
        self.assertGreater(len(impls), 0, "chunk_gated_delta_rule should have at least one impl")
        available = [i for i in impls if i.is_available()]
        self.assertGreater(len(available), 0, "chunk_gated_delta_rule should have at least one available impl")
        reset_default_manager()

    def test_oot_off_skips_dispatch(self):
        """When OOT is disabled, chunk_gated_delta_rule should not enter call_op."""
        from sglang.srt.layers.utils.oot_selector import is_oot_enabled_for

        with oot_env():  # no SGLANG_OOT_ENABLED
            enabled = is_oot_enabled_for("chunk_gated_delta_rule")
        self.assertFalse(enabled)

    def test_oot_whitelist_hits(self):
        """When whitelist contains chunk_gated_delta_rule, is_oot_enabled_for should return True."""
        from sglang.srt.layers.utils.oot_selector import is_oot_enabled_for

        with oot_env(SGLANG_OOT_ENABLED="1", SGLANG_OOT_WHITELIST="chunk_gated_delta_rule"):
            enabled = is_oot_enabled_for("chunk_gated_delta_rule")
        self.assertTrue(enabled)

    def test_oot_blacklist_blocks(self):
        """When blacklist contains chunk_gated_delta_rule, is_oot_enabled_for should return False."""
        from sglang.srt.layers.utils.oot_selector import is_oot_enabled_for

        with oot_env(SGLANG_OOT_ENABLED="1", SGLANG_OOT_BLACKLIST="chunk_gated_delta_rule"):
            enabled = is_oot_enabled_for("chunk_gated_delta_rule")
        self.assertFalse(enabled)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FLA ops")
    def test_reference_backend_smoke(self):
        """reference backend should return correct output shapes."""
        from sglang.srt.oot_dispatch.backends.reference.reference import ReferenceBackend
        import triton
    
        triton.set_allocator(
            lambda size, alignment, stream: torch.empty(size, device="cuda", dtype=torch.int8)
        )
    
        backend = ReferenceBackend()
        B, T, H, K, V = 1, 64, 4, 32, 32
        dtype = torch.bfloat16
        device = "cuda"
        q = torch.randn(B, T, H, K, dtype=dtype, device=device)
        k = torch.nn.functional.normalize(
            torch.randn(B, T, H, K, dtype=dtype, device=device), p=2, dim=-1
        )
        v = torch.randn(B, T, H, V, dtype=dtype, device=device)
        g = torch.nn.functional.logsigmoid(torch.rand(B, T, H, dtype=dtype, device=device))
        beta = torch.rand(B, T, H, dtype=dtype, device=device).sigmoid()
        scale = K ** -0.5

        POOL_SIZE = 10
        initial_state = torch.zeros(POOL_SIZE, H, K, V, dtype=dtype, device=device)
        initial_state_indices = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=device)
    
        out = backend.chunk_gated_delta_rule(
            q, k, v, g, beta, scale, initial_state, initial_state_indices, cu_seqlens, False, False
        )
        o, _, h = out
        self.assertEqual(o.shape, (B, T, H, V))
        self.assertEqual(h.shape[-3], H)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FLA ops")
    def test_flaggems_backend_smoke(self):
        """flaggems backend: either calls flag_gems.fused.FLA or falls back to native."""
        from sglang.srt.oot_dispatch.backends.flaggems.flaggems import FlagGemsBackend
        import triton
    
        triton.set_allocator(
            lambda size, alignment, stream: torch.empty(size, device="cuda", dtype=torch.int8)
        )
    
        backend = FlagGemsBackend()
        if not backend.is_available():
            self.skipTest("flag_gems is not available")

        B, T, H, K, V = 1, 64, 4, 32, 32
        dtype = torch.bfloat16
        device = "cuda"
        q = torch.randn(B, T, H, K, dtype=dtype, device=device)
        k = torch.nn.functional.normalize(
            torch.randn(B, T, H, K, dtype=dtype, device=device), p=2, dim=-1
        )
        v = torch.randn(B, T, H, V, dtype=dtype, device=device)
        g = torch.nn.functional.logsigmoid(torch.rand(B, T, H, dtype=torch.float32, device=device))
        beta = torch.rand(B, T, H, dtype=dtype, device=device).sigmoid()
        scale = K ** -0.5
        
        POOL_SIZE = 10
        initial_state = torch.zeros(POOL_SIZE, H, K, V, dtype=dtype, device=device)
        initial_state_indices = torch.tensor([0], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=device)
    
        out = backend.chunk_gated_delta_rule(
            q, k, v, g, beta, scale, initial_state, initial_state_indices, cu_seqlens, False, False
        )
        o, _, h = out
        self.assertEqual(o.shape, (B, T, H, V))


    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FLA ops")
    def test_flaggems_exact_match_with_native(self):
        """Compare FlagGems backend mathematical correctness against SGLang native implementation."""
        from sglang.srt.oot_dispatch.backends.flaggems.flaggems import FlagGemsBackend
        from sglang.srt.layers.attention.fla.chunk import ChunkGatedDeltaRuleFunction
        import triton
    
        triton.set_allocator(
            lambda size, alignment, stream: torch.empty(size, device="cuda", dtype=torch.int8)
        )
    
        backend = FlagGemsBackend()
        if not backend.is_available():
            self.skipTest("flag_gems is not available")
    
        torch.manual_seed(42)
    
        B, T, H, K, V = 1, 64, 4, 128, 128
        dtype = torch.bfloat16
        device = "cuda"
    
        q = torch.randn(B, T, H, K, dtype=dtype, device=device)
        k = torch.randn(B, T, H, K, dtype=dtype, device=device)
        v = torch.randn(B, T, H, V, dtype=dtype, device=device)
        g = torch.nn.functional.logsigmoid(torch.rand(B, T, H, dtype=torch.float32, device=device))
        beta = torch.rand(B, T, H, dtype=dtype, device=device).sigmoid()
        scale = K ** -0.5
    
        POOL_SIZE = 10
        initial_state_indices = torch.tensor([3], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=device)
    
        use_qk_l2norm = True
    
        pool_native = torch.zeros(POOL_SIZE, H, K, V, dtype=dtype, device=device)
    
        o_native, h_native = ChunkGatedDeltaRuleFunction.apply(
            q.clone(), k.clone(), v.clone(), g.clone(), beta.clone(), scale,
            pool_native, initial_state_indices, cu_seqlens, use_qk_l2norm
        )
        
        pool_oot = torch.zeros(POOL_SIZE, H, K, V, dtype=dtype, device=device)
        out_oot = backend.chunk_gated_delta_rule(
            q.clone(), k.clone(), v.clone(), g.clone(), beta.clone(), scale,
            pool_oot, initial_state_indices, cu_seqlens, False, use_qk_l2norm
        )
        o_oot = out_oot[0]

        target_idx = initial_state_indices[0].item()

        mask = torch.ones(POOL_SIZE, dtype=torch.bool, device=device)
        mask[target_idx] = False
        self.assertTrue(
            (pool_oot[mask] == 0).all().item(), 
            msg="FlagGems polluted the unallocated GPU memory pool."
        )

        atol, rtol = 1e-2, 2e-2

        torch.testing.assert_close(
            o_oot, 
            o_native, 
            rtol=rtol, 
            atol=atol, 
            msg=lambda msg: f"Forward output o is inconsistent.\n{msg}"
        )
        
        torch.testing.assert_close(
            pool_oot[target_idx], 
            pool_native[target_idx], 
            rtol=rtol, 
            atol=atol, 
            msg=lambda msg: f"Index: {target_idx} state write inconsistency.\n{msg}"
        )
        
        
class TestOOTFusedRecurrentGatedDeltaRule(unittest.TestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def test_registry_has_fused_recurrent(self):
        from sglang.srt.oot_dispatch import get_default_manager, reset_default_manager

        reset_default_manager()
        m = get_default_manager()
        m.ensure_initialized()
        snap = m.registry.snapshot()
        impls = snap.impls_by_op.get("fused_recurrent_gated_delta_rule", [])
        self.assertGreater(len(impls), 0)
        available = [i for i in impls if i.is_available()]
        self.assertGreater(len(available), 0)
        reset_default_manager()

    def test_oot_off_skips_dispatch(self):
        from sglang.srt.layers.utils.oot_selector import is_oot_enabled_for

        with oot_env():
            enabled = is_oot_enabled_for("fused_recurrent_gated_delta_rule")
        self.assertFalse(enabled)

    def test_oot_enabled_for_fused_recurrent(self):
        from sglang.srt.layers.utils.oot_selector import is_oot_enabled_for

        with oot_env(SGLANG_OOT_ENABLED="1"):
            enabled = is_oot_enabled_for("fused_recurrent_gated_delta_rule")
        self.assertTrue(enabled)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FLA ops")
    def test_reference_backend_smoke(self):
        from sglang.srt.oot_dispatch.backends.reference.reference import ReferenceBackend

        backend = ReferenceBackend()
        B, T, H, K, V = 1, 4, 4, 32, 32
        dtype = torch.bfloat16
        device = "cuda"
        q = torch.randn(B, T, H, K, dtype=dtype, device=device)
        k = torch.nn.functional.normalize(
            torch.randn(B, T, H, K, dtype=dtype, device=device), p=2, dim=-1
        )
        v = torch.randn(B, T, H, V, dtype=dtype, device=device)
        g = torch.nn.functional.logsigmoid(
            torch.rand(B, T, H, dtype=dtype, device=device)
        )
        beta = torch.ones(B, T, H, dtype=dtype, device=device)
        scale = K ** -0.5
        h0 = torch.zeros(B, H, K, V, dtype=dtype, device=device)
        initial_state_indices = torch.arange(B, dtype=torch.long, device=device)
        intermediate_buf = torch.zeros(B, H, K, V, dtype=dtype, device=device)
        intermediate_indices = torch.arange(B, dtype=torch.long, device=device)

        out = backend.fused_recurrent_gated_delta_rule(
            q, k, v, g, beta, scale,
            h0, initial_state_indices,
            None, False,
            False, False,
            intermediate_buf, intermediate_indices,
            None, None,
        )
        self.assertIsNotNone(out)


if __name__ == "__main__":
    unittest.main()
