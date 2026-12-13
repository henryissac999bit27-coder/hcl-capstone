from .base import Adapter, BotResponse
from .http_adapter import HttpAdapter
from .python_adapter import PythonAdapter

_TYPES = {"http": HttpAdapter, "python": PythonAdapter}


def build_adapter(cfg: dict) -> Adapter:
    """cfg is one bot's block from config.yaml; 'type' picks the adapter class."""
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind not in _TYPES:
        raise ValueError(f"unknown adapter type {kind!r}; choose from {sorted(_TYPES)}")
    return _TYPES[kind](**cfg)
