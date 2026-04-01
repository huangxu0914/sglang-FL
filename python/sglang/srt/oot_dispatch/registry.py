from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List

from .types import OpImpl


@dataclass(frozen=True)
class OpRegistrySnapshot:
    impls_by_op: Dict[str, List[OpImpl]]


class OpRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._impls_by_op: Dict[str, Dict[str, OpImpl]] = {}

    def register_impl(self, impl: OpImpl) -> None:
        with self._lock:
            by_id = self._impls_by_op.setdefault(impl.op_name, {})
            if impl.impl_id in by_id:
                raise ValueError(
                    f"Duplicate impl_id '{impl.impl_id}' for op='{impl.op_name}'"
                )
            by_id[impl.impl_id] = impl

    def register_many(self, impls: List[OpImpl]) -> None:
        for impl in impls:
            self.register_impl(impl)

    def snapshot(self) -> OpRegistrySnapshot:
        with self._lock:
            copied = {k: list(v.values()) for k, v in self._impls_by_op.items()}
            return OpRegistrySnapshot(impls_by_op=copied)
