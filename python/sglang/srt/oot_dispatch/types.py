from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional


class BackendImplKind(Enum):
    DEFAULT = "default"
    VENDOR = "vendor"
    REFERENCE = "reference"


@dataclass(frozen=True)
class OpImpl:
    op_name: str
    impl_id: str
    kind: BackendImplKind
    fn: Callable
    is_available: Callable[[], bool]
    vendor: Optional[str] = None
    priority: int = 100


def match_token(impl: OpImpl, token: str) -> bool:
    token = token.strip().lower()
    if token in {"default", "flagos"}:
        return impl.kind == BackendImplKind.DEFAULT
    if token == "vendor":
        return impl.kind == BackendImplKind.VENDOR
    if token == "reference":
        return impl.kind == BackendImplKind.REFERENCE
    if token.startswith("vendor:"):
        vendor = token.split(":", 1)[1]
        return impl.kind == BackendImplKind.VENDOR and (impl.vendor or "").lower() == vendor
    return impl.impl_id.lower() == token
