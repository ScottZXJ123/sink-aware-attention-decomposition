"""Offline sink-aware attention decomposition experiments."""

__all__ = ["load_config"]


def load_config(*args, **kwargs):
    from .config import load_config as _load_config

    return _load_config(*args, **kwargs)
