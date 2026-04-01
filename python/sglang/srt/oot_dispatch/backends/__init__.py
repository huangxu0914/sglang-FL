from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from .base import Backend


def _register_vendor_backends(registry) -> None:
    vendor_dir = Path(__file__).parent / "vendor"
    for module in pkgutil.iter_modules([str(vendor_dir)]):
        if module.name.startswith("_"):
            continue
        try:
            register_module = importlib.import_module(
                f"{__name__}.vendor.{module.name}.register_ops"
            )
            register_module.register_builtins(registry)
        except Exception:
            continue

def register_builtins(registry) -> None:
    from .flaggems.register_ops import register_builtins as register_flaggems
    from .reference.register_ops import register_builtins as register_reference

    register_flaggems(registry)
    register_reference(registry)
    _register_vendor_backends(registry)


__all__ = ["Backend", "register_builtins"]
