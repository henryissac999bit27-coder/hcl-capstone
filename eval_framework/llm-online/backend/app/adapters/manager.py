from typing import Dict
from .base import BaseAdapter


class AdapterManager:

    def __init__(self):
        self.adapters: Dict[str, BaseAdapter] = {}

    def register_adapter(
        self,
        name: str,
        adapter: BaseAdapter
    ):
        self.adapters[name] = adapter

    def get_adapter(self, name: str) -> BaseAdapter:

        if name not in self.adapters:
            raise ValueError(
                f"Adapter '{name}' is not registered"
            )

        return self.adapters[name]

    def list_adapters(self):
        return list(self.adapters.keys())