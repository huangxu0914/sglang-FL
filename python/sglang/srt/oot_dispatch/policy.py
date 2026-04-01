from __future__ import annotations

import contextvars
import json
import os
import threading
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from .config import get_config_path

_VALID_TOKENS = frozenset({"default", "flagos", "vendor", "reference"})
_OP_CONFIG_ENV = "SGLANG_OOT_OP_CONFIG"


def _parse_bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _parse_csv(value: str | Iterable[str] | None, default: List[str]) -> List[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        out = [x.strip() for x in value.split(",") if x.strip()]
    else:
        out = [str(x).strip() for x in value if str(x).strip()]
    return out or list(default)


def _parse_csv_set(value: str | Iterable[str] | None) -> Optional[frozenset[str]]:
    if value is None:
        return None
    if isinstance(value, str):
        items = [x.strip().lower() for x in value.split(",") if x.strip()]
    else:
        items = [str(x).strip().lower() for x in value if str(x).strip()]
    if not items:
        return None
    return frozenset(items)


def _normalize_token(token: str) -> str:
    token = token.strip().lower()
    if token == "flagos":
        return "default"
    return token


def _parse_per_op(value: str | Dict[str, object] | None) -> Dict[str, List[str]]:
    parsed: Dict[str, List[str]] = {}
    if not value:
        return parsed

    if isinstance(value, dict):
        for op_name, order in value.items():
            if isinstance(order, str):
                tokens = [x.strip() for x in order.split("|") if x.strip()]
            elif isinstance(order, list):
                tokens = [str(x).strip() for x in order if str(x).strip()]
            else:
                continue
            parsed[str(op_name)] = [_normalize_token(tok) for tok in tokens]
        return parsed

    for item in value.split(";"):
        if "=" not in item:
            continue
        op, order = item.split("=", 1)
        op = op.strip()
        if not op:
            continue
        parsed[op] = [_normalize_token(x) for x in order.split("|") if x.strip()]
    return parsed


def _normalize_prefer(raw: str | List[str] | Tuple[str, ...] | None) -> List[str]:
    if raw is None:
        return ["default", "vendor", "reference"]

    if isinstance(raw, str):
        normalized = _normalize_token(raw)
        if normalized in {"default", "vendor", "reference"}:
            if normalized == "default":
                return ["default", "vendor", "reference"]
            if normalized == "vendor":
                return ["vendor", "default", "reference"]
            return ["reference", "default", "vendor"]
        items = _parse_csv(raw, [])
    else:
        items = [str(x) for x in raw]

    out = [_normalize_token(x) for x in items if _normalize_token(x)]
    return out or ["default", "vendor", "reference"]


def _validated_order(order: List[str]) -> List[str]:
    validated: List[str] = []
    for token in order:
        token = _normalize_token(token)
        if token in _VALID_TOKENS or token.startswith("vendor:") or "." in token:
            validated.append(token)
    return validated


def _load_op_config_from_env() -> Optional[dict[str, str]]:
    config_path = os.environ.get(_OP_CONFIG_ENV, "").strip()
    if not config_path:
        return None
    if not os.path.isfile(config_path):
        raise ValueError(f"{_OP_CONFIG_ENV} file not found: {config_path}")

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            parsed = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid {_OP_CONFIG_ENV} JSON file.") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"{_OP_CONFIG_ENV} must be a JSON object.")

    normalized: dict[str, str] = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"{_OP_CONFIG_ENV} must map strings to strings.")
        normalized[key] = value
    return normalized


def get_op_config() -> Optional[dict[str, str]]:
    return _load_op_config_from_env()


@dataclass(frozen=True)
class SelectionPolicy:
    prefer: Tuple[str, ...]
    strict: bool
    per_op_order: Tuple[Tuple[str, Tuple[str, ...]], ...]
    deny_vendors: frozenset[str]
    allow_vendors: Optional[frozenset[str]]

    @classmethod
    def create(
        cls,
        prefer: List[str],
        strict: bool,
        per_op_order: Dict[str, List[str]],
        deny_vendors: Optional[frozenset[str]],
        allow_vendors: Optional[frozenset[str]],
    ) -> "SelectionPolicy":
        cleaned_prefer = tuple(_validated_order(prefer))
        if not cleaned_prefer:
            cleaned_prefer = ("default", "vendor", "reference")

        cleaned_per_op = tuple(
            sorted(
                (
                    op,
                    tuple(_validated_order(order)),
                )
                for op, order in per_op_order.items()
                if _validated_order(order)
            )
        )
        return cls(
            prefer=cleaned_prefer,
            strict=strict,
            per_op_order=cleaned_per_op,
            deny_vendors=deny_vendors or frozenset(),
            allow_vendors=allow_vendors,
        )

    def order_for(self, op_name: str) -> List[str]:
        for name, order in self.per_op_order:
            if name == op_name:
                return list(order)
        return list(self.prefer)

    def vendor_allowed(self, vendor_name: Optional[str]) -> bool:
        if not vendor_name:
            return True
        vendor_name = vendor_name.lower()
        if vendor_name in self.deny_vendors:
            return False
        if self.allow_vendors is not None and vendor_name not in self.allow_vendors:
            return False
        return True

    def fingerprint(self) -> str:
        parts = [
            f"prefer={','.join(self.prefer)}",
            f"strict={int(self.strict)}",
        ]
        if self.allow_vendors is not None:
            parts.append(f"allow={','.join(sorted(self.allow_vendors))}")
        if self.deny_vendors:
            parts.append(f"deny={','.join(sorted(self.deny_vendors))}")
        if self.per_op_order:
            encoded = ";".join(f"{op}={'|'.join(order)}" for op, order in self.per_op_order)
            parts.append(f"per_op={encoded}")
        return ";".join(parts)


class PolicyManager:
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        if hasattr(self, "_policy_epoch"):
            return
        self._policy_epoch = 0
        self._policy_epoch_lock = threading.Lock()
        self._global_policy: Optional[SelectionPolicy] = None
        self._global_policy_lock = threading.Lock()
        self._policy_var: contextvars.ContextVar[Optional[SelectionPolicy]] = (
            contextvars.ContextVar("sglang_oot_selection_policy", default=None)
        )

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls.__new__(cls)
                    cls._instance.__init__()
        return cls._instance

    def get_policy_epoch(self) -> int:
        return self._policy_epoch

    def bump_policy_epoch(self) -> int:
        with self._policy_epoch_lock:
            self._policy_epoch += 1
            return self._policy_epoch

    def get_policy(self) -> SelectionPolicy:
        ctx_policy = self._policy_var.get()
        if ctx_policy is not None:
            return ctx_policy

        if self._global_policy is None:
            with self._global_policy_lock:
                if self._global_policy is None:
                    self._global_policy = self._policy_from_env()
        return self._global_policy

    def set_global_policy(self, policy: SelectionPolicy) -> SelectionPolicy:
        with self._global_policy_lock:
            old_policy = self._global_policy
            self._global_policy = policy
            self.bump_policy_epoch()
            return old_policy if old_policy else self._policy_from_env()

    def reset_global_policy(self) -> None:
        with self._global_policy_lock:
            self._global_policy = None
            self.bump_policy_epoch()

    def create_policy_context(self, policy: SelectionPolicy):
        return _PolicyContext(self, policy)

    def _policy_from_config_dict(self, cfg: dict) -> SelectionPolicy:
        return SelectionPolicy.create(
            prefer=_normalize_prefer(cfg.get("prefer")),
            strict=_parse_bool(cfg.get("strict"), default=False),
            per_op_order=_parse_per_op(cfg.get("op_backends")),
            deny_vendors=_parse_csv_set(cfg.get("deny_vendors")),
            allow_vendors=_parse_csv_set(cfg.get("allow_vendors")),
        )

    def _policy_from_config(self, config_path: str) -> SelectionPolicy:
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"Config file '{config_path}' not found.")
        from .config.utils import _load_yaml

        cfg = _load_yaml(config_path)
        if cfg is None:
            raise ValueError(f"Failed to load config file '{config_path}'")
        return self._policy_from_config_dict(cfg)

    @staticmethod
    def _parse_op_config(value: Dict[str, str]) -> Dict[str, List[str]]:
        result: Dict[str, List[str]] = {}
        for op_name, backend in value.items():
            key = backend.strip().lower()
            if key not in {"default", "flagos", "vendor", "reference"}:
                raise ValueError(f"Unsupported backend '{backend}' for op '{op_name}'.")
            result[op_name] = [_normalize_token(key)]
        return result

    def _policy_from_env(self) -> SelectionPolicy:
        config_path = os.environ.get("SGLANG_OOT_CONFIG", "").strip()
        if config_path and os.path.isfile(config_path):
            return self._policy_from_config(config_path)

        platform_policy = None
        platform_config_path = get_config_path()
        if platform_config_path:
            platform_policy = self._policy_from_config(str(platform_config_path))

        env_prefer_raw = os.environ.get("SGLANG_OOT_PREFER", "").strip()
        env_strict_raw = os.environ.get("SGLANG_OOT_STRICT", "").strip()
        env_per_op_raw = os.environ.get("SGLANG_OOT_PER_OP", "").strip()
        env_allow_raw = os.environ.get("SGLANG_OOT_ALLOW_VENDORS", "").strip()
        env_deny_raw = os.environ.get("SGLANG_OOT_DENY_VENDORS", "").strip()

        if env_prefer_raw:
            prefer = _normalize_prefer(env_prefer_raw)
        elif platform_policy:
            prefer = list(platform_policy.prefer)
        else:
            prefer = ["default", "vendor", "reference"]

        if env_strict_raw:
            strict = _parse_bool(env_strict_raw, default=False)
        elif platform_policy:
            strict = platform_policy.strict
        else:
            strict = False

        if env_allow_raw:
            allow = _parse_csv_set(env_allow_raw)
        elif platform_policy:
            allow = platform_policy.allow_vendors
        else:
            allow = None

        if env_deny_raw:
            deny = _parse_csv_set(env_deny_raw)
        elif platform_policy:
            deny = platform_policy.deny_vendors
        else:
            deny = frozenset()

        op_config = get_op_config()
        if op_config:
            per_op = self._parse_op_config(op_config)
        elif env_per_op_raw:
            per_op = _parse_per_op(env_per_op_raw)
        elif platform_policy:
            per_op = {k: list(v) for k, v in platform_policy.per_op_order}
        else:
            per_op = {}

        return SelectionPolicy.create(
            prefer=prefer,
            strict=strict,
            per_op_order=per_op,
            deny_vendors=deny,
            allow_vendors=allow,
        )


class _PolicyContext:
    def __init__(self, manager: PolicyManager, policy: SelectionPolicy):
        self._manager = manager
        self._policy = policy
        self._token: Optional[contextvars.Token] = None

    def __enter__(self) -> "_PolicyContext":
        self._token = self._manager._policy_var.set(self._policy)
        self._manager.bump_policy_epoch()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._token is not None:
            self._manager._policy_var.reset(self._token)
            self._manager.bump_policy_epoch()


def get_policy_epoch() -> int:
    return PolicyManager.get_instance().get_policy_epoch()


def bump_policy_epoch() -> int:
    return PolicyManager.get_instance().bump_policy_epoch()


def get_policy() -> SelectionPolicy:
    return PolicyManager.get_instance().get_policy()


def set_global_policy(policy: SelectionPolicy) -> SelectionPolicy:
    return PolicyManager.get_instance().set_global_policy(policy)


def reset_global_policy() -> None:
    PolicyManager.get_instance().reset_global_policy()


def policy_from_env() -> SelectionPolicy:
    return PolicyManager.get_instance()._policy_from_env()


def policy_from_config(config_path: str) -> SelectionPolicy:
    return PolicyManager.get_instance()._policy_from_config(config_path)


def policy_context(policy: SelectionPolicy) -> _PolicyContext:
    return PolicyManager.get_instance().create_policy_context(policy)


def with_strict_mode() -> _PolicyContext:
    current = get_policy()
    return policy_context(
        SelectionPolicy.create(
            prefer=list(current.prefer),
            strict=True,
            per_op_order={k: list(v) for k, v in current.per_op_order},
            deny_vendors=current.deny_vendors,
            allow_vendors=current.allow_vendors,
        )
    )


def with_preference(prefer: str | List[str] | Tuple[str, ...]) -> _PolicyContext:
    current = get_policy()
    return policy_context(
        SelectionPolicy.create(
            prefer=_normalize_prefer(prefer),
            strict=current.strict,
            per_op_order={k: list(v) for k, v in current.per_op_order},
            deny_vendors=current.deny_vendors,
            allow_vendors=current.allow_vendors,
        )
    )


def with_allowed_vendors(*vendors: str) -> _PolicyContext:
    current = get_policy()
    return policy_context(
        SelectionPolicy.create(
            prefer=list(current.prefer),
            strict=current.strict,
            per_op_order={k: list(v) for k, v in current.per_op_order},
            deny_vendors=current.deny_vendors,
            allow_vendors=frozenset(vendors),
        )
    )


def with_denied_vendors(*vendors: str) -> _PolicyContext:
    current = get_policy()
    denied = set(current.deny_vendors)
    denied.update(vendors)
    return policy_context(
        SelectionPolicy.create(
            prefer=list(current.prefer),
            strict=current.strict,
            per_op_order={k: list(v) for k, v in current.per_op_order},
            deny_vendors=frozenset(denied),
            allow_vendors=current.allow_vendors,
        )
    )
