from __future__ import annotations

import torch

import flag_gems


class FLOps:
    """MoE-local helper ops mirroring the flag_gems replacement points in vllm_fl."""

    @staticmethod
    def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        return flag_gems.modules.activation.gems_silu_and_mul(x1, x2)

    @staticmethod
    def gelu_and_mul(x: torch.Tensor, approximate: str = "none") -> torch.Tensor:
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        return flag_gems.fused.gelu_and_mul(x1, x2, approximate)

    @staticmethod
    def topk_softmax(
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
        token_expert_indices: torch.Tensor,
        gating_output: torch.Tensor,
        renormalize: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flag_gems.topk_softmax(
            topk_weights,
            topk_indices,
            token_expert_indices,
            gating_output,
            renormalize,
        )
        return topk_weights, topk_indices

    @staticmethod
    def moe_sum(
        input: torch.Tensor,
        output: torch.Tensor,
        routed_scaling_factor: float = 1.0,
    ) -> None:
        flag_gems.moe_sum(input, output)
        if routed_scaling_factor != 1.0:
            output.mul_(routed_scaling_factor)

    @staticmethod
    def moe_align_block_size(
        topk_ids: torch.Tensor,
        block_size: int,
        num_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if topk_ids.numel() < num_experts:
            max_num_tokens_padded = topk_ids.numel() * block_size
        else:
            max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
        sorted_ids = torch.empty(
            (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
        )
        max_num_m_blocks = max_num_tokens_padded // block_size
        expert_ids = torch.empty(
            (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
        )
        num_tokens_post_pad = torch.empty(
            (1,), dtype=torch.int32, device=topk_ids.device
        )
        flag_gems.moe_align_block_size_triton(
            topk_ids=topk_ids,
            num_experts=num_experts,
            block_size=block_size,
            sorted_token_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_post_pad=num_tokens_post_pad,
        )
        return sorted_ids, expert_ids, num_tokens_post_pad
