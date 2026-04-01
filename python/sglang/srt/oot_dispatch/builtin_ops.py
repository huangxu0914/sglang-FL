from __future__ import annotations

from sglang.srt.oot_dispatch.registry import OpRegistry


def register_builtins(registry: OpRegistry) -> None:
    from . import backends

    backends.register_builtins(registry)
