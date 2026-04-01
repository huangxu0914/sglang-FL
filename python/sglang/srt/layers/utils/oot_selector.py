from __future__ import annotations

from sglang.srt.environ import envs


def _to_set(values) -> set[str]:
    return {x.strip() for x in values if x and x.strip()}


def is_oot_enabled_for(op_name: str) -> bool:
    if not envs.SGLANG_OOT_ENABLED.get():
        return False

    whitelist = _to_set(envs.SGLANG_OOT_WHITELIST.get())
    blacklist = _to_set(envs.SGLANG_OOT_BLACKLIST.get())

    if whitelist and op_name not in whitelist:
        return False
    if op_name in blacklist:
        return False
    return True
