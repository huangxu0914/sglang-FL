import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.moe.fused_moe_fl import FLOps, fused_experts as oot_fused_experts
from sglang.srt.layers.moe.fused_moe_triton.fused_moe import (
    fused_experts as native_fused_experts,
)
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import BypassedTopKOutput, StandardTopKOutput, TopKConfig
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


@contextmanager
def temporary_env(**changes):
    old = {}
    for key, value in changes.items():
        old[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class TestOOTMoE(unittest.TestCase):
    def setUp(self) -> None:
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.x = torch.randn(2, 8, dtype=torch.float32)
        self.topk_output = StandardTopKOutput(
            topk_weights=torch.tensor([[0.7, 0.3], [0.6, 0.4]], dtype=torch.float32),
            topk_ids=torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
            router_logits=torch.randn(2, 2, dtype=torch.float32),
        )
        self.dispatch_output = StandardDispatchOutput(
            hidden_states=self.x,
            hidden_states_scale=None,
            topk_output=self.topk_output,
        )

    @staticmethod
    def _make_cuda_case():
        x = torch.randn(4, 8, dtype=torch.float16, device="cuda")
        topk_output = StandardTopKOutput(
            topk_weights=torch.tensor(
                [[0.7, 0.3], [0.6, 0.4], [0.8, 0.2], [0.5, 0.5]],
                dtype=torch.float32,
                device="cuda",
            ),
            topk_ids=torch.tensor(
                [[0, 1], [1, 0], [0, 1], [1, 0]],
                dtype=torch.int64,
                device="cuda",
            ),
            router_logits=torch.randn(4, 2, dtype=torch.float16, device="cuda"),
        )
        moe_runner_config = MoeRunnerConfig(
            num_experts=2,
            num_local_experts=2,
            hidden_size=8,
            intermediate_size_per_partition=8,
            top_k=2,
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
            inplace=False,
            no_combine=False,
            routed_scaling_factor=1.0,
        )
        layer = SimpleNamespace(
            moe_runner_config=moe_runner_config,
            num_local_experts=2,
            num_experts=2,
            moe_tp_size=1,
            moe_ep_size=1,
            w13_weight=torch.randn(2, 16, 8, dtype=torch.float16, device="cuda"),
            w2_weight=torch.randn(2, 8, 8, dtype=torch.float16, device="cuda"),
            w13_weight_bias=None,
            w2_weight_bias=None,
        )
        dispatch_output = StandardDispatchOutput(
            hidden_states=x,
            hidden_states_scale=None,
            topk_output=topk_output,
        )
        return layer, dispatch_output

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA is required for flag_gems topk_softmax validation",
    )
    def test_flops_topk_softmax_matches_torch(self):
        logits = torch.tensor(
            [[1.0, 2.0, 0.5], [0.1, -0.4, 0.8]], dtype=torch.float32, device="cuda"
        )
        weights = torch.empty(2, 2, dtype=torch.float32, device="cuda")
        indices = torch.empty(2, 2, dtype=torch.int32, device="cuda")
        token_expert_indices = torch.empty(2, 2, dtype=torch.int32, device="cuda")

        out_weights, out_indices = FLOps.topk_softmax(
            weights, indices, token_expert_indices, logits, True
        )

        ref_weights, ref_indices = torch.topk(
            torch.softmax(logits, dim=-1, dtype=torch.float32), 2, dim=-1
        )
        ref_weights = ref_weights / ref_weights.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(out_weights, ref_weights)
        self.assertTrue(torch.equal(out_indices, ref_indices.to(dtype=torch.int32)))

    def test_unquantized_fused_moe_method_falls_back_when_oot_helper_fails(self):
        sentinel = torch.randn_like(self.x)
        method = UnquantizedFusedMoEMethod()
        method.moe_runner_config = MoeRunnerConfig(
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
        )
        layer = SimpleNamespace(moe_runner_config=method.moe_runner_config)

        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="unquantized_fused_moe_method",
            SGLANG_OOT_STRICT="1",
        ), patch(
            "sglang.srt.layers.moe.fused_moe_fl.fused_experts",
            side_effect=RuntimeError("boom"),
        ), patch.object(
            UnquantizedFusedMoEMethod,
            "forward_cpu",
            return_value=SimpleNamespace(hidden_states=sentinel),
        ) as fallback:
            out = method.forward_oot(layer, self.dispatch_output).hidden_states

        fallback.assert_called_once()
        self.assertIs(out, sentinel)

    def test_fused_moe_forward_uses_oot_branch_when_enabled(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="fused_moe",
            SGLANG_OOT_BLACKLIST=None,
        ):
            layer = object.__new__(FusedMoE)
            torch.nn.Module.__init__(layer)
            layer.quant_method = SimpleNamespace(forward_oot=object())
            layer.forward_oot = Mock(return_value="oot")
            layer.forward_impl = Mock(return_value="native")

            out = FusedMoE.forward(layer, self.x, self.topk_output)

        self.assertEqual(out, "oot")
        layer.forward_oot.assert_called_once()
        layer.forward_impl.assert_not_called()

    def test_fused_moe_forward_uses_native_branch_when_oot_disabled(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="0",
            SGLANG_OOT_WHITELIST="fused_moe",
            SGLANG_OOT_BLACKLIST=None,
        ):
            layer = object.__new__(FusedMoE)
            torch.nn.Module.__init__(layer)
            layer.quant_method = SimpleNamespace(forward_oot=object())
            layer.forward_oot = Mock(return_value="oot")
            layer.forward_impl = Mock(return_value="native")

            out = FusedMoE.forward(layer, self.x, self.topk_output)

        self.assertEqual(out, "native")
        layer.forward_oot.assert_not_called()
        layer.forward_impl.assert_called_once()

    def test_fused_moe_forward_oot_normalizes_bypassed_topk(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="fused_moe",
            SGLANG_OOT_BLACKLIST=None,
        ):
            layer = object.__new__(FusedMoE)
            torch.nn.Module.__init__(layer)
            layer.layer_id = 0
            captured = {}

            def fake_dispatch(hidden_states, topk_output):
                captured["topk_output"] = topk_output
                return StandardDispatchOutput(
                    hidden_states=hidden_states,
                    hidden_states_scale=None,
                    topk_output=topk_output,
                )

            layer.quant_method = SimpleNamespace(
                forward_oot=lambda layer, dispatch_output: SimpleNamespace(
                    hidden_states=dispatch_output.hidden_states
                )
            )
            layer.dispatcher = SimpleNamespace(
                dispatch=fake_dispatch,
                combine=lambda combine_input: combine_input.hidden_states,
            )
            layer.moe_tp_size = 1
            layer.moe_ep_size = 1
            layer.reduce_results = False
            bypassed = BypassedTopKOutput(
                hidden_states=self.x,
                router_logits=torch.tensor([[0.1, 1.1], [1.2, -0.2]], dtype=torch.float32),
                topk_config=TopKConfig(top_k=1, renormalize=False, torch_native=True),
            )

            with patch(
                "sglang.srt.layers.moe.fused_moe_triton.layer.get_tp_group",
                return_value=SimpleNamespace(),
            ), patch(
                "sglang.srt.layers.moe.fused_moe_triton.layer.is_allocation_symmetric",
                return_value=False,
            ), patch(
                "sglang.srt.layers.moe.fused_moe_triton.layer.use_symmetric_memory"
            ) as mock_use_symmetric_memory:
                mock_use_symmetric_memory.return_value.__enter__.return_value = None
                mock_use_symmetric_memory.return_value.__exit__.return_value = False
                out = FusedMoE.forward(layer, self.x, bypassed)

        self.assertTrue(torch.equal(out, self.x))
        self.assertIsInstance(captured["topk_output"], StandardTopKOutput)

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA is required for MoE OOT/native numeric comparisons",
    )
    def test_cuda_oot_helper_matches_sglang_native(self):
        layer, dispatch_output = self._make_cuda_case()

        oot = oot_fused_experts(layer, dispatch_output).hidden_states
        native = native_fused_experts(
            dispatch_output.hidden_states.clone(),
            layer.w13_weight,
            layer.w2_weight,
            dispatch_output.topk_output,
            layer.moe_runner_config,
            layer.w13_weight_bias,
            layer.w2_weight_bias,
        )

        torch.testing.assert_close(oot, native, atol=1e-2, rtol=1e-2)

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA is required for MoE OOT/native numeric comparisons",
    )
    def test_cuda_unquantized_forward_oot_matches_native(self):
        layer, dispatch_output = self._make_cuda_case()
        method = UnquantizedFusedMoEMethod()
        method.create_moe_runner(layer, layer.moe_runner_config)

        oot = method.forward_oot(layer, dispatch_output).hidden_states
        native = method.forward_cuda(layer, dispatch_output).hidden_states

        torch.testing.assert_close(oot, native, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
