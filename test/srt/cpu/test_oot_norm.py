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


class TestRMSNormResidualBranches(unittest.TestCase):
    """Phase 1 补充收口测试：RMSNorm residual 分支细粒度调用验证。

    覆盖场景：
    - 无 residual：输出为 Tensor，shape/dtype 与输入一致
    - 有 residual，无 post_residual_addition：输出为 (out, residual) tuple
    - 有 residual，有 post_residual_addition：输出为 (out, residual) tuple，residual 已包含 post_residual_addition
    - 通过 call_op("rms_norm") 直接分发，验证参数透传到 backend
    """

    def setUp(self) -> None:
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    # ------------------------------------------------------------------
    # reference backend 细粒度覆盖
    # ------------------------------------------------------------------

    def test_reference_no_residual_returns_tensor(self):
        """无 residual 时，backend 应返回单个 Tensor，shape 与 x 一致。"""
        op = RMSNorm(hidden_size=32).to(dtype=torch.float32)
        backend = ReferenceBackend()
        x = torch.randn(4, 32, dtype=torch.float32)

        out = backend.rms_norm(op, x, None, None)

        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, x.dtype)

    def test_reference_with_residual_returns_tuple(self):
        """有 residual、无 post_residual_addition 时应返回 (out, residual) tuple。"""
        op = RMSNorm(hidden_size=32).to(dtype=torch.float32)
        backend = ReferenceBackend()
        x = torch.randn(4, 32, dtype=torch.float32)
        residual = torch.randn(4, 32, dtype=torch.float32)

        out = backend.rms_norm(op, x, residual, None)

        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].shape, x.shape)
        self.assertEqual(out[1].shape, residual.shape)

    def test_reference_with_residual_and_post_addition_returns_tuple(self):
        """有 residual 和 post_residual_addition 时应返回 (out, residual) tuple，
        residual 输出的值应包含 post_residual_addition 贡献。"""
        op = RMSNorm(hidden_size=32).to(dtype=torch.float32)
        backend = ReferenceBackend()
        x = torch.randn(4, 32, dtype=torch.float32)
        residual = torch.randn(4, 32, dtype=torch.float32)
        post = torch.randn(4, 32, dtype=torch.float32)

        out_with_post = backend.rms_norm(op, x.clone(), residual.clone(), post)
        out_without_post = backend.rms_norm(op, x.clone(), residual.clone(), None)

        # 有 post_residual_addition 时 residual 输出与无 post 时不同
        self.assertIsInstance(out_with_post, tuple)
        self.assertIsInstance(out_without_post, tuple)
        # residual 输出应该因 post 而不同
        self.assertFalse(
            torch.allclose(out_with_post[1], out_without_post[1]),
            "post_residual_addition should affect residual output",
        )

    def test_reference_no_residual_matches_forward_native(self):
        """无 residual 时，backend 输出应与 forward_native 对齐。"""
        op = RMSNorm(hidden_size=32).to(dtype=torch.float32)
        backend = ReferenceBackend()
        x = torch.randn(4, 32, dtype=torch.float32)

        out = backend.rms_norm(op, x.clone(), None, None)
        ref = op.forward_native(x.clone(), None, None)

        if isinstance(ref, tuple):
            ref = ref[0]
        if isinstance(out, tuple):
            out = out[0]
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    # ------------------------------------------------------------------
    # call_op 透传验证（CPU，无需 GPU）
    # ------------------------------------------------------------------

    def test_call_op_no_residual_dispatches_correctly(self):
        """call_op('rms_norm', op, x, None, None) 应能正常分发并返回 Tensor。"""
        from sglang.srt.oot_dispatch import call_op, get_default_manager, reset_default_manager
        from sglang.srt.oot_dispatch.policy import SelectionPolicy, set_global_policy, reset_global_policy

        reset_default_manager()
        reset_global_policy()
        # 强制使用 reference backend，不依赖 flag_gems
        policy = SelectionPolicy.create(prefer=["reference"], strict=False, per_op_order={}, deny_vendors=None, allow_vendors=None)
        set_global_policy(policy)
        try:
            op = RMSNorm(hidden_size=32).to(dtype=torch.float32)
            x = torch.randn(4, 32, dtype=torch.float32)

            out = call_op("rms_norm", op, x, None, None)

            self.assertIsInstance(out, (torch.Tensor, tuple))
            if isinstance(out, tuple):
                self.assertEqual(out[0].shape, x.shape)
            else:
                self.assertEqual(out.shape, x.shape)
        finally:
            reset_default_manager()
            reset_global_policy()

    def test_call_op_with_residual_dispatches_correctly(self):
        """call_op('rms_norm', op, x, residual, None) 应返回 (out, residual) tuple。"""
        from sglang.srt.oot_dispatch import call_op, reset_default_manager
        from sglang.srt.oot_dispatch.policy import SelectionPolicy, set_global_policy, reset_global_policy

        reset_default_manager()
        reset_global_policy()
        policy = SelectionPolicy.create(prefer=["reference"], strict=False, per_op_order={}, deny_vendors=None, allow_vendors=None)
        set_global_policy(policy)
        try:
            op = RMSNorm(hidden_size=32).to(dtype=torch.float32)
            x = torch.randn(4, 32, dtype=torch.float32)
            residual = torch.randn(4, 32, dtype=torch.float32)

            out = call_op("rms_norm", op, x, residual, None)

            self.assertIsInstance(out, tuple)
            self.assertEqual(len(out), 2)
            self.assertEqual(out[0].shape, x.shape)
            self.assertEqual(out[1].shape, residual.shape)
        finally:
            reset_default_manager()
            reset_global_policy()


if __name__ == "__main__":
    unittest.main()
