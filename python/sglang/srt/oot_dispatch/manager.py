from __future__ import annotations

import os
import threading
from typing import Callable, Dict, List, Optional, Tuple

from .policy import get_policy, get_policy_epoch
from .registry import OpRegistry
from .types import OpImpl, match_token


_DISPATCH_DEBUG = os.getenv("SGLANG_OOT_DISPATCH_DEBUG", "0") in {"1", "true", "True"}


class OpManager:
    def __init__(self, registry: Optional[OpRegistry] = None) -> None:
        self._lock = threading.RLock()
        self._registry = registry or OpRegistry()
        self._initialized = False
        self._dispatch_cache: Dict[Tuple[str, str, int], Callable] = {}

    @property
    def registry(self) -> OpRegistry:
        return self._registry

    def ensure_initialized(self) -> None:
        with self._lock:
            if self._initialized:
                return
            from . import builtin_ops

            builtin_ops.register_builtins(self._registry)
            self._initialized = True

    def _resolve_candidates(self, op_name: str) -> List[OpImpl]:
        self.ensure_initialized()
        snap = self._registry.snapshot()
        all_impls = list(snap.impls_by_op.get(op_name, []))
        policy = get_policy()
        available = [
            impl
            for impl in all_impls
            if impl.is_available() and policy.vendor_allowed(impl.vendor)
        ]
        if not available:
            raise RuntimeError(f"No available implementation for op '{op_name}'")

        ordered: List[OpImpl] = []
        seen: set[str] = set()
        order = policy.order_for(op_name)
        for token in order:
            matched = [x for x in available if match_token(x, token)]
            matched.sort(key=lambda x: x.priority, reverse=True)
            for impl in matched:
                if impl.impl_id not in seen:
                    ordered.append(impl)
                    seen.add(impl.impl_id)

        if not ordered:
            raise RuntimeError(
                f"No implementation selected for op '{op_name}'. "
                f"Candidates: {[impl.impl_id for impl in available]}, Order: {order}"
            )
        return ordered

    def resolve(self, op_name: str) -> Callable:
        policy = get_policy()
        cache_key = (op_name, policy.fingerprint(), get_policy_epoch())
        cached = self._dispatch_cache.get(cache_key)
        if cached is not None:
            return cached

        candidates = self._resolve_candidates(op_name)
        selected = candidates[0]
        if _DISPATCH_DEBUG:
            print(f"[SGLANG_OOT] resolve op={op_name} impl={selected.impl_id}")
        self._dispatch_cache[cache_key] = selected.fn
        return selected.fn

    def call(self, op_name: str, *args, **kwargs):
        policy = get_policy()
        candidates = self._resolve_candidates(op_name)

        enable_fallback = policy.strict

        if not enable_fallback:
            if _DISPATCH_DEBUG:
                print(f"[SGLANG_OOT] call op={op_name} impl={candidates[0].impl_id}")
            return candidates[0].fn(*args, **kwargs)

        last_error = None
        for impl in candidates:
            try:
                if _DISPATCH_DEBUG:
                    print(f"[SGLANG_OOT] call op={op_name} impl={impl.impl_id}")
                return impl.fn(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                last_error = e
                continue
        raise RuntimeError(
            f"All implementations failed for op '{op_name}'. last_error={last_error}"
        ) from last_error


_DEFAULT_MANAGER: Optional[OpManager] = None
_DEFAULT_LOCK = threading.RLock()


def get_default_manager() -> OpManager:
    global _DEFAULT_MANAGER
    with _DEFAULT_LOCK:
        if _DEFAULT_MANAGER is None:
            _DEFAULT_MANAGER = OpManager()
        return _DEFAULT_MANAGER


def reset_default_manager() -> None:
    global _DEFAULT_MANAGER
    with _DEFAULT_LOCK:
        _DEFAULT_MANAGER = None
