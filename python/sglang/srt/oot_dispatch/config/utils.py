from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml


_CONFIG_DIR = Path(__file__).parent


def get_platform_name() -> str:
    platform_override = os.environ.get("SGLANG_OOT_PLATFORM", "").strip().lower()
    if platform_override:
        return platform_override

    try:
        import torch

        if hasattr(torch, "npu") and torch.npu.is_available():
            return "ascend"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001
        pass

    return "default"


def get_config_path(platform: Optional[str] = None) -> Optional[Path]:
    if platform is None:
        platform = get_platform_name()

    config_file = _CONFIG_DIR / f"{platform}.yaml"
    if config_file.exists():
        return config_file

    default_file = _CONFIG_DIR / "default.yaml"
    if default_file.exists():
        return default_file
    return None


def _load_yaml(path: str | Path) -> Optional[dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if isinstance(data, dict):
            return data
    except Exception:  # noqa: BLE001
        return None
    return None


def get_effective_config() -> dict[str, Any]:
    user_config_path = os.environ.get("SGLANG_OOT_CONFIG", "").strip()
    if user_config_path:
        cfg = _load_yaml(user_config_path)
        if cfg is not None:
            return cfg

    path = get_config_path()
    if path is None:
        return {}

    cfg = _load_yaml(path)
    return cfg or {}
