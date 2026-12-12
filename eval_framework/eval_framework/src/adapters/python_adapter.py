"""Wrap a plain Python function: function(question, history) -> str | dict."""
from __future__ import annotations
import importlib
from .base import Adapter


class PythonAdapter(Adapter):
    def __init__(self, target, name="python_bot", **_):
        super().__init__(name)
        if callable(target):
            self.fn = target
        else:                                            # "package.module:function"
            mod, _, fn = target.partition(":")
            self.fn = getattr(importlib.import_module(mod), fn)

    def _call(self, question, history):
        out = self.fn(question, history)
        return {"answer": out} if isinstance(out, str) else dict(out)
