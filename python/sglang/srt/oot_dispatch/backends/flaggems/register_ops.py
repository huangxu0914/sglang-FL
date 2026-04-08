from __future__ import annotations

from sglang.srt.oot_dispatch.registry import OpRegistry
from sglang.srt.oot_dispatch.types import BackendImplKind, OpImpl

from .flaggems import FlagGemsBackend
from .utils import use_flaggems_op


def register_builtins(registry: OpRegistry) -> None:
    backend = FlagGemsBackend()
    impls = [
        OpImpl(
            op_name="silu_and_mul",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.silu_and_mul,
            is_available=backend.is_available,
            priority=150,
        ),
        OpImpl(
            op_name="rms_norm",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.rms_norm,
            is_available=backend.is_available,
            priority=150,
        ),
        OpImpl(
            op_name="rotary_embedding",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.rotary_embedding,
            is_available=backend.is_available,
            priority=150,
        ),
        OpImpl(
            op_name="attention_backend",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.attention_backend,
            is_available=backend.is_available,
            priority=150,
        ),
        OpImpl(
            op_name="gelu_and_mul",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.gelu_and_mul,
            is_available=backend.is_available,
            priority=150,
        ),
        OpImpl(
            op_name="chunk_gated_delta_rule",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.chunk_gated_delta_rule,
            is_available=backend.is_available,
            priority=150,
        ),
        OpImpl(
            op_name="fused_recurrent_gated_delta_rule",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=backend.fused_recurrent_gated_delta_rule,
            is_available=backend.is_available,
            priority=150,
        ),
    ]
    filtered = [impl for impl in impls if use_flaggems_op(impl.op_name)]
    registry.register_many(filtered)
