"""
Phase 1 补充收口测试：MultiPlatformOp.forward() 真实入口的 OOT 路由验证。

覆盖场景：
- OOT 全局关闭：forward() 走平台原生路径，不进 forward_oot
- OOT 全局开启：forward() 走 forward_oot
- whitelist 命中：forward() 走 forward_oot
- whitelist 未命中：forward() 走平台原生路径
- blacklist 拦截：forward() 走平台原生路径
- whitelist 命中但 blacklist 也命中：blacklist 优先，走平台原生路径
"""

import os
import unittest
from contextlib import contextmanager

import torch

from sglang.srt.layers.utils.multi_platform import MultiPlatformOp


@contextmanager
def oot_env(**env_updates):
    """设置 OOT 相关环境变量，退出时恢复原值。"""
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


class _TrackingOp(MultiPlatformOp):
    """仅用于路由测试的最小 MultiPlatformOp 实现，记录调用路径。"""

    op_name_for_oot = "test_tracking_op"

    def __init__(self):
        self._oot_calls = 0
        self._native_calls = 0
        super().__init__()

    def forward_oot(self, x: torch.Tensor) -> torch.Tensor:
        self._oot_calls += 1
        return x

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        self._native_calls += 1
        return x

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_native(x)

    def forward_npu(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_native(x)


class TestMultiPlatformOotRouting(unittest.TestCase):
    """测试 MultiPlatformOp.forward() 在不同 OOT 配置下的路由行为。"""

    def _make_input(self) -> torch.Tensor:
        return torch.randn(2, 8)

    # ------------------------------------------------------------------
    # OOT 关闭场景
    # ------------------------------------------------------------------

    def test_oot_disabled_routes_to_native(self):
        """默认不开启 OOT，forward() 应走平台原生路径，不进 forward_oot。"""
        with oot_env():  # 不设 SGLANG_OOT_ENABLED
            op = _TrackingOp()
        self.assertNotEqual(op._forward_method, op.forward_oot)
        op(self._make_input())
        self.assertEqual(op._oot_calls, 0)

    def test_oot_explicit_zero_routes_to_native(self):
        """SGLANG_OOT_ENABLED=0 时应走原生路径。"""
        with oot_env(SGLANG_OOT_ENABLED="0"):
            op = _TrackingOp()
        self.assertNotEqual(op._forward_method, op.forward_oot)
        op(self._make_input())
        self.assertEqual(op._oot_calls, 0)

    # ------------------------------------------------------------------
    # OOT 开启场景
    # ------------------------------------------------------------------

    def test_oot_enabled_routes_to_forward_oot(self):
        """SGLANG_OOT_ENABLED=1 且无 whitelist/blacklist 时，forward() 应走 forward_oot。"""
        with oot_env(SGLANG_OOT_ENABLED="1"):
            op = _TrackingOp()
        self.assertEqual(op._forward_method, op.forward_oot)
        op(self._make_input())
        self.assertEqual(op._oot_calls, 1)
        self.assertEqual(op._native_calls, 0)

    # ------------------------------------------------------------------
    # Whitelist 场景
    # ------------------------------------------------------------------

    def test_whitelist_hit_routes_to_forward_oot(self):
        """whitelist 包含 op_name 时应走 forward_oot。"""
        with oot_env(SGLANG_OOT_ENABLED="1", SGLANG_OOT_WHITELIST="test_tracking_op"):
            op = _TrackingOp()
        self.assertEqual(op._forward_method, op.forward_oot)
        op(self._make_input())
        self.assertEqual(op._oot_calls, 1)

    def test_whitelist_miss_routes_to_native(self):
        """whitelist 非空但不包含 op_name 时，应走原生路径。"""
        with oot_env(SGLANG_OOT_ENABLED="1", SGLANG_OOT_WHITELIST="other_op"):
            op = _TrackingOp()
        self.assertNotEqual(op._forward_method, op.forward_oot)
        op(self._make_input())
        self.assertEqual(op._oot_calls, 0)

    def test_whitelist_multiple_ops_hit(self):
        """whitelist 包含多个算子，op_name 在其中时应走 forward_oot。"""
        with oot_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="silu_and_mul,test_tracking_op,rms_norm",
        ):
            op = _TrackingOp()
        self.assertEqual(op._forward_method, op.forward_oot)

    def test_whitelist_multiple_ops_miss(self):
        """whitelist 包含多个算子但不含 op_name 时应走原生路径。"""
        with oot_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="silu_and_mul,rms_norm",
        ):
            op = _TrackingOp()
        self.assertNotEqual(op._forward_method, op.forward_oot)

    # ------------------------------------------------------------------
    # Blacklist 场景
    # ------------------------------------------------------------------

    def test_blacklist_blocks_forward_oot(self):
        """blacklist 包含 op_name 时即使 OOT 开启也应走原生路径。"""
        with oot_env(SGLANG_OOT_ENABLED="1", SGLANG_OOT_BLACKLIST="test_tracking_op"):
            op = _TrackingOp()
        self.assertNotEqual(op._forward_method, op.forward_oot)
        op(self._make_input())
        self.assertEqual(op._oot_calls, 0)

    def test_blacklist_only_affects_matching_op(self):
        """blacklist 仅拦截命中的 op_name，不影响其他 op 的路由逻辑。"""
        with oot_env(SGLANG_OOT_ENABLED="1", SGLANG_OOT_BLACKLIST="other_op"):
            op = _TrackingOp()
        self.assertEqual(op._forward_method, op.forward_oot)

    # ------------------------------------------------------------------
    # Whitelist + Blacklist 同时命中
    # ------------------------------------------------------------------

    def test_blacklist_overrides_whitelist(self):
        """blacklist 优先级高于 whitelist：whitelist 命中但 blacklist 也命中时走原生路径。"""
        with oot_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="test_tracking_op",
            SGLANG_OOT_BLACKLIST="test_tracking_op",
        ):
            op = _TrackingOp()
        self.assertNotEqual(op._forward_method, op.forward_oot)
        op(self._make_input())
        self.assertEqual(op._oot_calls, 0)

    # ------------------------------------------------------------------
    # 多次调用一致性
    # ------------------------------------------------------------------

    def test_forward_method_consistent_across_calls(self):
        """连续多次调用 forward()，每次都走同一路径（forward_oot）。"""
        with oot_env(SGLANG_OOT_ENABLED="1"):
            op = _TrackingOp()
        x = self._make_input()
        for _ in range(5):
            op(x)
        self.assertEqual(op._oot_calls, 5)
        self.assertEqual(op._native_calls, 0)

    # ------------------------------------------------------------------
    # 无 op_name_for_oot 的子类不受 OOT 影响
    # ------------------------------------------------------------------

    def test_op_without_op_name_ignores_oot(self):
        """没有声明 op_name_for_oot 的子类，即使 OOT 开启也走原生路径。"""

        class _NoOotOp(MultiPlatformOp):
            # op_name_for_oot = None  (default from base class)
            def forward_native(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def forward_npu(self, x: torch.Tensor) -> torch.Tensor:
                return x

        with oot_env(SGLANG_OOT_ENABLED="1"):
            op = _NoOotOp()
        self.assertNotEqual(op._forward_method, op.forward_oot)


if __name__ == "__main__":
    unittest.main()
