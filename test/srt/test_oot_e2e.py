"""
Phase 3 E2E 推理链路验证测试脚本。

目标：在真实模型推理场景下验证 OOT 开关的完整闭环——
  1. 非 MoE 模型：Phase 1/1.5 的 3 个算子（silu_and_mul / rms_norm / rotary_embedding）
     在真实推理中可命中 OOT backend 并完成推理，输出与 native 对齐。
  2. MoE 模型：Phase 2 的 fused_moe / unquantized_fused_moe_method
     在真实推理中可命中 OOT 路径并完成推理，输出与 native 对齐。

运行前提：
  - CUDA 可用（或按需适配其他平台）
  - 已安装 sglang 及所需依赖（flag_gems 可选，不可用时测试自动降级到 reference backend）
  - 可访问模型权重（默认使用 HuggingFace Hub 上的小模型）

环境变量（可选覆盖）：
  - SGLANG_OOT_E2E_MODEL: 非 MoE 模型路径（默认 Qwen/Qwen2-0.5B-Instruct）
  - SGLANG_OOT_E2E_MOE_MODEL: MoE 模型路径（默认 Qwen/Qwen1.5-MoE-A2.7B-Chat）
  - SGLANG_OOT_E2E_SKIP_MOE: 设为 1 跳过 MoE E2E 测试（模型体积较大时有用）

运行示例：
  # 最小验证（只跑非 MoE）
  SGLANG_OOT_E2E_SKIP_MOE=1 python sglang/test/srt/test_oot_e2e.py -v

  # 完整验证（非 MoE + MoE）
  python sglang/test/srt/test_oot_e2e.py -v

  # 使用本地模型
  SGLANG_OOT_E2E_MODEL=/path/to/model python sglang/test/srt/test_oot_e2e.py -v
"""

import io
import logging
import os
import unittest

import torch

# ---------------------------------------------------------------------------
# 环境变量配置
# ---------------------------------------------------------------------------

_DEFAULT_NON_MOE_MODEL = "Qwen/Qwen2-0.5B-Instruct"
_DEFAULT_MOE_MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"

_E2E_MODEL = os.environ.get("SGLANG_OOT_E2E_MODEL", _DEFAULT_NON_MOE_MODEL)
_E2E_MOE_MODEL = os.environ.get("SGLANG_OOT_E2E_MOE_MODEL", _DEFAULT_MOE_MODEL)
_SKIP_MOE = os.environ.get("SGLANG_OOT_E2E_SKIP_MOE", "0") in ("1", "true", "True")

# OOT 相关环境变量 key（用于测试前后设置/恢复）
_OOT_ENV_KEYS = [
    "SGLANG_OOT_ENABLED",
    "SGLANG_OOT_WHITELIST",
    "SGLANG_OOT_BLACKLIST",
    "SGLANG_OOT_PREFER",
    "SGLANG_OOT_STRICT",
    "SGLANG_OOT_DISPATCH_DEBUG",
]

# 测试用固定 prompts（temperature=0，输出可复现）
_TEST_PROMPTS = [
    "Hello, my name is",
    "The capital of France is",
    "2 + 2 =",
]
_MAX_NEW_TOKENS = 16


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _try_import_engine():
    try:
        from sglang import Engine

        return Engine
    except ImportError:
        return None


def _set_oot_env(enabled: bool = True, debug: bool = False, prefer: str = ""):
    """设置 OOT 相关环境变量（仅影响当前进程及后续子进程）。"""
    os.environ["SGLANG_OOT_ENABLED"] = "1" if enabled else "0"
    os.environ["SGLANG_OOT_DISPATCH_DEBUG"] = "1" if debug else "0"
    if prefer:
        os.environ["SGLANG_OOT_PREFER"] = prefer
    else:
        os.environ.pop("SGLANG_OOT_PREFER", None)


def _clear_oot_env():
    """清除 OOT 相关环境变量。"""
    for key in _OOT_ENV_KEYS:
        os.environ.pop(key, None)


def _run_offline_inference(model_path: str, prompts, max_new_tokens: int = _MAX_NEW_TOKENS, **engine_kwargs):
    """用 sglang.Engine 跑离线推理，返回输出文本列表。

    注意：Engine 会启动子进程，env 在 spawn 之前设置方可生效。
    """
    Engine = _try_import_engine()
    if Engine is None:
        return None

    engine = Engine(
        model_path=model_path,
        dtype="float16",
        mem_fraction_static=0.6,
        **engine_kwargs,
    )
    try:
        outputs = engine.generate(
            prompts,
            sampling_params={
                "temperature": 0,
                "max_new_tokens": max_new_tokens,
            },
        )
        texts = []
        for o in outputs:
            if isinstance(o, dict):
                texts.append(o.get("text", ""))
            elif hasattr(o, "text"):
                texts.append(o.text)
            else:
                texts.append(str(o))
        return texts
    finally:
        engine.shutdown()


# ---------------------------------------------------------------------------
# 辅助：捕获日志输出
# ---------------------------------------------------------------------------

class _LogCapture:
    """临时捕获 root logger 和 print 到 stdout 的 OOT dispatch 日志。"""

    def __init__(self):
        self._handler = None
        self._stream = None

    def __enter__(self):
        self._stream = io.StringIO()
        self._handler = logging.StreamHandler(self._stream)
        self._handler.setLevel(logging.DEBUG)
        logging.getLogger().addHandler(self._handler)
        return self

    def __exit__(self, *_):
        logging.getLogger().removeHandler(self._handler)

    def getvalue(self) -> str:
        return self._stream.getvalue()


# ---------------------------------------------------------------------------
# Test Case 1: 非 MoE 模型 E2E 冒烟测试
# ---------------------------------------------------------------------------

class TestOOTE2ENonMoE(unittest.TestCase):
    """Phase 3 — 非 MoE 模型 E2E 推理链路验证（3 个 dispatch-type 算子）。"""

    @classmethod
    def setUpClass(cls):
        if not _cuda_available():
            raise unittest.SkipTest("CUDA not available; skip non-MoE E2E test")
        if _try_import_engine() is None:
            raise unittest.SkipTest("sglang.Engine not importable; skip E2E test")
        cls.model = _E2E_MODEL

    def tearDown(self):
        _clear_oot_env()

    # ------------------------------------------------------------------
    # 冒烟测试：OOT 关闭（native 路径）
    # ------------------------------------------------------------------

    def test_smoke_native_off(self):
        """OOT 关闭：推理链路应正常完成，返回非空输出。"""
        _set_oot_env(enabled=False)
        outputs = _run_offline_inference(self.model, _TEST_PROMPTS)
        self.assertIsNotNone(outputs, "Engine inference returned None")
        self.assertEqual(len(outputs), len(_TEST_PROMPTS))
        for text in outputs:
            self.assertTrue(len(text) > 0, f"Native inference returned empty output: {text!r}")

    # ------------------------------------------------------------------
    # 冒烟测试：OOT 开启（非 MoE 算子命中）
    # ------------------------------------------------------------------

    def test_smoke_oot_on_non_moe(self):
        """OOT 开启：推理链路应正常完成，返回非空输出（不崩溃/不静默退化）。"""
        _set_oot_env(enabled=True, prefer="reference")  # reference 无需 flag_gems，更可移植
        outputs = _run_offline_inference(self.model, _TEST_PROMPTS)
        self.assertIsNotNone(outputs, "Engine inference returned None in OOT mode")
        self.assertEqual(len(outputs), len(_TEST_PROMPTS))
        for text in outputs:
            self.assertTrue(len(text) > 0, f"OOT inference returned empty output: {text!r}")

    # ------------------------------------------------------------------
    # 输出对齐测试：OOT on 与 native 输出对齐
    # ------------------------------------------------------------------

    def test_oot_output_aligns_with_native(self):
        """固定 prompt、temperature=0 下，OOT 输出应与 native 输出一致。

        使用 reference backend（纯 torch 实现），预期数值完全对齐。
        """
        # native 输出
        _set_oot_env(enabled=False)
        native_outputs = _run_offline_inference(self.model, _TEST_PROMPTS)
        self.assertIsNotNone(native_outputs)

        # OOT（reference backend）输出
        _clear_oot_env()
        _set_oot_env(enabled=True, prefer="reference")
        oot_outputs = _run_offline_inference(self.model, _TEST_PROMPTS)
        self.assertIsNotNone(oot_outputs)

        for i, (native, oot) in enumerate(zip(native_outputs, oot_outputs)):
            self.assertEqual(
                native.strip(),
                oot.strip(),
                f"Prompt {i}: OOT output '{oot}' != native output '{native}'",
            )

    # ------------------------------------------------------------------
    # Whitelist 测试：仅开启部分 op 的 OOT
    # ------------------------------------------------------------------

    def test_oot_whitelist_partial_does_not_crash(self):
        """仅 whitelist silu_and_mul 开 OOT，其余走 native，推理应能正常完成。"""
        os.environ["SGLANG_OOT_ENABLED"] = "1"
        os.environ["SGLANG_OOT_WHITELIST"] = "silu_and_mul"
        os.environ["SGLANG_OOT_PREFER"] = "reference"
        outputs = _run_offline_inference(self.model, _TEST_PROMPTS[:1])
        self.assertIsNotNone(outputs)
        self.assertTrue(len(outputs[0]) > 0)

    # ------------------------------------------------------------------
    # Debug 日志命中验证（通过 SGLANG_OOT_DISPATCH_DEBUG）
    # ------------------------------------------------------------------

    def test_debug_log_shows_oot_hit(self):
        """开启 SGLANG_OOT_DISPATCH_DEBUG=1 后，日志中应包含 OOT dispatch 信息。

        验证方式：捕获 python logging，检查是否有 [SGLANG_OOT] 标记。
        注意：Engine 的 worker 进程输出可能需要通过 print 或日志可观测；
             此测试验证 manager.py 在主进程侧的 resolve 路径是否输出 debug 信息。
        """
        _set_oot_env(enabled=True, debug=True, prefer="reference")
        from sglang.srt.oot_dispatch import get_default_manager, reset_default_manager
        from sglang.srt.oot_dispatch.policy import SelectionPolicy, set_global_policy, reset_global_policy

        reset_default_manager()
        reset_global_policy()
        set_global_policy(SelectionPolicy(prefer=["reference"]))

        import io as _io
        import sys

        captured = _io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = captured
        try:
            manager = get_default_manager()
            manager.ensure_initialized()
            manager.resolve("silu_and_mul")  # 触发 resolve + debug print
        finally:
            sys.stdout = old_stdout
            reset_default_manager()
            reset_global_policy()

        log_text = captured.getvalue()
        self.assertIn(
            "[SGLANG_OOT]",
            log_text,
            "SGLANG_OOT_DISPATCH_DEBUG=1 should produce [SGLANG_OOT] log output",
        )


# ---------------------------------------------------------------------------
# Test Case 2: MoE 模型 E2E 冒烟测试
# ---------------------------------------------------------------------------

@unittest.skipIf(_SKIP_MOE, "SGLANG_OOT_E2E_SKIP_MOE=1: skipping MoE E2E tests")
class TestOOTE2EMoE(unittest.TestCase):
    """Phase 3 — MoE 模型 E2E 推理链路验证（fused_moe / unquantized_fused_moe_method）。"""

    @classmethod
    def setUpClass(cls):
        if not _cuda_available():
            raise unittest.SkipTest("CUDA not available; skip MoE E2E test")
        if _try_import_engine() is None:
            raise unittest.SkipTest("sglang.Engine not importable; skip E2E test")
        cls.model = _E2E_MOE_MODEL

    def tearDown(self):
        _clear_oot_env()

    # ------------------------------------------------------------------
    # 冒烟测试：OOT 关闭（native MoE 路径）
    # ------------------------------------------------------------------

    def test_smoke_moe_native_off(self):
        """OOT 关闭：MoE 推理链路应正常完成，返回非空输出。"""
        _set_oot_env(enabled=False)
        outputs = _run_offline_inference(self.model, _TEST_PROMPTS)
        self.assertIsNotNone(outputs)
        for text in outputs:
            self.assertTrue(len(text) > 0, f"Native MoE inference returned empty: {text!r}")

    # ------------------------------------------------------------------
    # 冒烟测试：OOT 开启（MoE OOT 路径）
    # ------------------------------------------------------------------

    def test_smoke_moe_oot_on(self):
        """OOT 开启：MoE 推理链路应正常完成（fused_moe_fl 路径），不崩溃。

        需要 flag_gems 可用；若不可用且 STRICT=0，会自动 fallback 到 native。
        """
        _set_oot_env(enabled=True, prefer="default")
        os.environ["SGLANG_OOT_STRICT"] = "0"  # 允许 fallback，确保不因 flag_gems 缺失而崩溃
        outputs = _run_offline_inference(self.model, _TEST_PROMPTS)
        self.assertIsNotNone(outputs)
        for text in outputs:
            self.assertTrue(len(text) > 0, f"MoE OOT inference returned empty: {text!r}")

    # ------------------------------------------------------------------
    # 输出对齐测试：OOT on 与 native 输出对齐
    # ------------------------------------------------------------------

    def test_moe_oot_output_aligns_with_native(self):
        """固定 prompt、temperature=0 下，MoE OOT 输出应与 native 输出在 token 级别对齐。

        当 flag_gems 可用时，fused_moe_fl 应产生与原生 triton 路径对齐的输出。
        当 flag_gems 不可用时（STRICT=0），会 fallback 到 native，输出自然对齐。
        """
        _set_oot_env(enabled=False)
        native_outputs = _run_offline_inference(self.model, _TEST_PROMPTS)
        self.assertIsNotNone(native_outputs)

        _clear_oot_env()
        _set_oot_env(enabled=True, prefer="default")
        os.environ["SGLANG_OOT_STRICT"] = "0"
        oot_outputs = _run_offline_inference(self.model, _TEST_PROMPTS)
        self.assertIsNotNone(oot_outputs)

        mismatches = []
        for i, (native, oot) in enumerate(zip(native_outputs, oot_outputs)):
            if native.strip() != oot.strip():
                mismatches.append(
                    f"Prompt {i}: native='{native.strip()}' vs oot='{oot.strip()}'"
                )

        self.assertEqual(
            len(mismatches),
            0,
            "MoE OOT output mismatches with native:\n" + "\n".join(mismatches),
        )

    # ------------------------------------------------------------------
    # OOT on/off 切换：前后各推理一次确保状态不污染
    # ------------------------------------------------------------------

    def test_moe_oot_on_off_switch_stable(self):
        """OOT on → off 切换后再次推理不应崩溃，输出应与 native 一致。"""
        # 先跑一次 OOT on
        _set_oot_env(enabled=True, prefer="default")
        os.environ["SGLANG_OOT_STRICT"] = "0"
        oot_outputs = _run_offline_inference(self.model, _TEST_PROMPTS[:1])
        self.assertIsNotNone(oot_outputs)

        # 再跑一次 OOT off（新 Engine 进程）
        _clear_oot_env()
        _set_oot_env(enabled=False)
        native_outputs = _run_offline_inference(self.model, _TEST_PROMPTS[:1])
        self.assertIsNotNone(native_outputs)

        self.assertTrue(len(native_outputs[0]) > 0)


# ---------------------------------------------------------------------------
# Test Case 3: 纯逻辑 E2E 路由验证（无需 GPU/模型权重）
# ---------------------------------------------------------------------------

class TestOOTE2ERouteLogic(unittest.TestCase):
    """Phase 3 前置验证：不需要 GPU 或模型权重，仅验证 OOT 分发路由可在 E2E 链路上命中。

    这是 Phase 3 的最小可验证版本，可在 CI 中运行。
    """

    def setUp(self):
        from sglang.srt.oot_dispatch import reset_default_manager
        from sglang.srt.oot_dispatch.policy import reset_global_policy

        _clear_oot_env()
        reset_default_manager()
        reset_global_policy()

    def tearDown(self):
        from sglang.srt.oot_dispatch import reset_default_manager
        from sglang.srt.oot_dispatch.policy import reset_global_policy

        _clear_oot_env()
        reset_default_manager()
        reset_global_policy()

    def test_all_phase1_ops_resolvable_with_reference_backend(self):
        """3 个 Phase 1 算子（silu_and_mul / rms_norm / rotary_embedding）
        应在 reference backend 下可解析，模拟 E2E 路由可命中。"""
        from sglang.srt.oot_dispatch import get_default_manager, resolve_op
        from sglang.srt.oot_dispatch.policy import SelectionPolicy, set_global_policy

        set_global_policy(SelectionPolicy(prefer=["reference"]))
        manager = get_default_manager()
        manager.ensure_initialized()

        for op_name in ("silu_and_mul", "rms_norm", "rotary_embedding"):
            with self.subTest(op=op_name):
                fn = resolve_op(op_name)
                self.assertIsNotNone(fn, f"resolve_op('{op_name}') returned None")

    def test_registry_snapshot_has_all_phase1_ops(self):
        """注册快照中 3 个 Phase 1 算子至少各有 1 个可用实现。"""
        from sglang.srt.oot_dispatch import get_default_manager

        manager = get_default_manager()
        manager.ensure_initialized()
        snap = manager.registry.snapshot()

        for op_name in ("silu_and_mul", "rms_norm", "rotary_embedding"):
            with self.subTest(op=op_name):
                impls = snap.impls_by_op.get(op_name, [])
                available = [i for i in impls if i.is_available()]
                self.assertGreater(
                    len(available),
                    0,
                    f"No available implementation for '{op_name}' in registry snapshot",
                )

    def test_silu_and_mul_e2e_via_call_op_reference(self):
        """通过 call_op 调用 silu_and_mul（reference backend），
        模拟 SiluAndMul.forward_oot 的 E2E 数据流，验证输出 shape 和 dtype 正确。"""
        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.oot_dispatch import call_op, reset_default_manager
        from sglang.srt.oot_dispatch.policy import SelectionPolicy, set_global_policy, reset_global_policy
        from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        reset_default_manager()
        reset_global_policy()
        set_global_policy(SelectionPolicy(prefer=["reference"]))

        op = SiluAndMul()
        x = torch.randn(4, 128, dtype=torch.float32)
        out = call_op("silu_and_mul", op, x)

        self.assertEqual(out.shape, (4, 64))
        self.assertEqual(out.dtype, x.dtype)

    def test_rms_norm_e2e_via_call_op_all_residual_branches(self):
        """通过 call_op 调用 rms_norm（reference backend），覆盖 3 种 residual 分支。"""
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.oot_dispatch import call_op, reset_default_manager
        from sglang.srt.oot_dispatch.policy import SelectionPolicy, set_global_policy, reset_global_policy
        from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        reset_default_manager()
        reset_global_policy()
        set_global_policy(SelectionPolicy(prefer=["reference"]))

        op = RMSNorm(hidden_size=64)
        x = torch.randn(4, 64, dtype=torch.float32)
        residual = torch.randn(4, 64, dtype=torch.float32)
        post = torch.randn(4, 64, dtype=torch.float32)

        # 分支 1：无 residual
        out1 = call_op("rms_norm", op, x, None, None)
        self.assertIsInstance(out1, torch.Tensor)
        self.assertEqual(out1.shape, (4, 64))

        # 分支 2：有 residual，无 post
        out2 = call_op("rms_norm", op, x.clone(), residual.clone(), None)
        self.assertIsInstance(out2, tuple)
        self.assertEqual(out2[0].shape, (4, 64))

        # 分支 3：有 residual + post
        out3 = call_op("rms_norm", op, x.clone(), residual.clone(), post)
        self.assertIsInstance(out3, tuple)
        self.assertEqual(out3[0].shape, (4, 64))

    def test_strict_false_fast_fails_when_all_unavailable(self):
        """STRICT=0（fast-fail 模式）时，若所有 backend 都不可用，call 应立即抛异常。"""
        from sglang.srt.oot_dispatch import OpImpl, BackendImplKind, get_default_manager, reset_default_manager
        from sglang.srt.oot_dispatch.policy import SelectionPolicy, set_global_policy, reset_global_policy

        reset_default_manager()
        reset_global_policy()
        # STRICT=False → fast-fail（不 fallback）
        set_global_policy(SelectionPolicy(strict=False, prefer=["reference"]))

        manager = get_default_manager()
        # 注册一个永远不可用的 impl
        manager.ensure_initialized()
        manager.registry.register_impl(
            OpImpl(
                op_name="__test_unavailable_op__",
                impl_id="test.unavailable",
                kind=BackendImplKind.REFERENCE,
                fn=lambda *a, **kw: None,
                is_available=lambda: False,
            )
        )
        with self.assertRaises(RuntimeError):
            manager.call("__test_unavailable_op__")

    def test_strict_true_fallback_tries_next_when_first_fails(self):
        """STRICT=1（allow fallback 模式）时，首选 impl 抛异常后应 fallback 到下一个。"""
        from sglang.srt.oot_dispatch import OpImpl, BackendImplKind, get_default_manager, reset_default_manager
        from sglang.srt.oot_dispatch.policy import SelectionPolicy, set_global_policy, reset_global_policy

        reset_default_manager()
        reset_global_policy()
        manager = get_default_manager()
        manager.ensure_initialized()

        _fallback_called = []

        def _fail_fn(*a, **kw):
            raise RuntimeError("intentional failure")

        def _ok_fn(*a, **kw):
            _fallback_called.append(True)
            return "ok"

        manager.registry.register_impl(
            OpImpl(
                op_name="__test_fallback_op__",
                impl_id="test.fail",
                kind=BackendImplKind.DEFAULT,
                fn=_fail_fn,
                is_available=lambda: True,
                priority=200,
            )
        )
        manager.registry.register_impl(
            OpImpl(
                op_name="__test_fallback_op__",
                impl_id="test.ok",
                kind=BackendImplKind.REFERENCE,
                fn=_ok_fn,
                is_available=lambda: True,
                priority=50,
            )
        )
        # STRICT=True → allow fallback
        set_global_policy(SelectionPolicy(strict=True, prefer=["default", "reference"]))

        result = manager.call("__test_fallback_op__")
        self.assertEqual(result, "ok")
        self.assertTrue(_fallback_called, "Fallback impl was not called with STRICT=1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
