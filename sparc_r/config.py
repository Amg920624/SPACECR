"""Configuration loading for SPARC-R.

The whole system is driven by a single YAML file (``configs/default.yaml``).
``load_config`` returns a nested :class:`Config` object that supports both
attribute and key access, with deep-merge of user overrides on top of the
defaults.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).parent / "configs" / "default.yaml"


class Config(dict):
    """Dict with attribute access: ``cfg.ranking.weights.shape``."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[name] = value
        return value


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(
    path: Optional[str | Path] = None, overrides: Optional[dict] = None
) -> Config:
    """Load the default config, optionally merged with a user YAML and dict."""
    with open(DEFAULT_CONFIG_PATH) as fh:
        cfg = yaml.safe_load(fh)
    if path is not None:
        with open(path) as fh:
            user = yaml.safe_load(fh) or {}
        cfg = _deep_merge(cfg, user)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return Config(cfg)
