from __future__ import annotations

from .manager import OpManager, get_default_manager, reset_default_manager
from .policy import (
    PolicyManager,
    SelectionPolicy,
    bump_policy_epoch,
    get_op_config,
    get_policy,
    get_policy_epoch,
    policy_context,
    policy_from_config,
    policy_from_env,
    reset_global_policy,
    set_global_policy,
    with_allowed_vendors,
    with_denied_vendors,
    with_preference,
    with_strict_mode,
)
from .registry import OpRegistry, OpRegistrySnapshot
from .types import BackendImplKind, OpImpl, match_token


def call_op(op_name: str, *args, **kwargs):
    return get_default_manager().call(op_name, *args, **kwargs)


def resolve_op(op_name: str):
    return get_default_manager().resolve(op_name)


__all__ = [
    "OpImpl",
    "BackendImplKind",
    "match_token",
    "OpRegistry",
    "OpRegistrySnapshot",
    "SelectionPolicy",
    "PolicyManager",
    "get_policy",
    "get_policy_epoch",
    "bump_policy_epoch",
    "set_global_policy",
    "reset_global_policy",
    "policy_from_env",
    "policy_from_config",
    "policy_context",
    "with_strict_mode",
    "with_preference",
    "with_allowed_vendors",
    "with_denied_vendors",
    "get_op_config",
    "OpManager",
    "get_default_manager",
    "reset_default_manager",
    "call_op",
    "resolve_op",
]
