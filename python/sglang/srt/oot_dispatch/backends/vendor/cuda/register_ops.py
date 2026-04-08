from __future__ import annotations

from sglang.srt.oot_dispatch.registry import OpRegistry
from sglang.srt.oot_dispatch.types import BackendImplKind, OpImpl

from .cuda import CudaBackend


def register_builtins(registry: OpRegistry) -> None:
    backend = CudaBackend()
    impls = [
        OpImpl(
            op_name="silu_and_mul",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.silu_and_mul,
            is_available=backend.is_available,
            vendor=backend.vendor,
            priority=140,
        ),
        OpImpl(
            op_name="rms_norm",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.rms_norm,
            is_available=backend.is_available,
            vendor=backend.vendor,
            priority=140,
        ),
        OpImpl(
            op_name="rotary_embedding",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.rotary_embedding,
            is_available=backend.is_available,
            vendor=backend.vendor,
            priority=140,
        ),
        OpImpl(
            op_name="attention_backend",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.attention_backend,
            is_available=backend.is_available,
            vendor=backend.vendor,
            priority=140,
        ),
        OpImpl(
            op_name="gelu_and_mul",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.gelu_and_mul,
            is_available=backend.is_available,
            vendor=backend.vendor,
            priority=140,
        ),
        OpImpl(
            op_name="chunk_gated_delta_rule",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.chunk_gated_delta_rule,
            is_available=backend.is_available,
            vendor=backend.vendor,
            priority=140,
        ),
        OpImpl(
            op_name="fused_recurrent_gated_delta_rule",
            impl_id="vendor.cuda",
            kind=BackendImplKind.VENDOR,
            fn=backend.fused_recurrent_gated_delta_rule,
            is_available=backend.is_available,
            vendor=backend.vendor,
            priority=140,
        ),
    ]
    registry.register_many(impls)
