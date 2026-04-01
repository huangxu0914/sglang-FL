from __future__ import annotations

import os
from typing import Optional


def _parse_list(name: str) -> Optional[list[str]]:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def use_flaggems_op(op_name: str, default: bool = True) -> bool:
    use_flaggems = os.environ.get("USE_FLAGGEMS")
    if use_flaggems is not None and use_flaggems.lower() not in {"1", "true", "yes"}:
        return False
    if use_flaggems is None and not default:
        return False

    whitelist = _parse_list("SGLANG_OOT_FLAGOS_WHITELIST")
    blacklist = _parse_list("SGLANG_OOT_FLAGOS_BLACKLIST")

    if whitelist and blacklist:
        raise ValueError(
            "Cannot set both SGLANG_OOT_FLAGOS_WHITELIST and "
            "SGLANG_OOT_FLAGOS_BLACKLIST."
        )

    if whitelist is not None:
        return op_name in whitelist
    if blacklist is not None:
        return op_name not in blacklist
    return True
