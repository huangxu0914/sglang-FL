from __future__ import annotations

from sglang.srt.oot_dispatch.registry import OpRegistry
from sglang.srt.oot_dispatch.types import BackendImplKind, OpImpl

from .reference import ReferenceBackend


def register_builtins(registry: OpRegistry) -> None:
    backend = ReferenceBackend()
    impls = [
        OpImpl(
            op_name="silu_and_mul",
            impl_id="reference.torch",
            kind=BackendImplKind.REFERENCE,
            fn=backend.silu_and_mul,
            is_available=backend.is_available,
            priority=100,
        ),
        OpImpl(
            op_name="rms_norm",
            impl_id="reference.torch",
            kind=BackendImplKind.REFERENCE,
            fn=backend.rms_norm,
            is_available=backend.is_available,
            priority=100,
        ),
        OpImpl(
            op_name="rotary_embedding",
            impl_id="reference.torch",
            kind=BackendImplKind.REFERENCE,
            fn=backend.rotary_embedding,
            is_available=backend.is_available,
            priority=100,
        ),
        OpImpl(
            op_name="attention_backend",
            impl_id="reference.torch",
            kind=BackendImplKind.REFERENCE,
            fn=backend.attention_backend,
            is_available=backend.is_available,
            priority=100,
        ),
    ]
    registry.register_many(impls)
