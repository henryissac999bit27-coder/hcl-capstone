"""The one interface the evaluator knows about.

Every chatbot, however it is exposed, is wrapped in an Adapter that returns a
BotResponse. The runner, judge and metrics only ever see BotResponse.
"""
from __future__ import annotations
import time
from abc import ABC, abstractmethod
from typing import Any
from pydantic import BaseModel, Field


class BotResponse(BaseModel):
    answer: str = ""
    contexts: list[str] = Field(default_factory=list)   # retrieved text chunks; [] if the bot has no retrieval
    route: str | None = None                            # small_talk | retrieve | direct_answer, if the bot reports it
    latency_s: float = 0.0                              # measured by the adapter, not trusted from the bot
    tokens: dict[str, int] = Field(default_factory=dict)  # {"prompt":..,"completion":..,"total":..} when available
    trace: dict[str, Any] = Field(default_factory=dict) # anything extra the bot returns (steps, scores, ...)
    error: str | None = None                            # set when the call failed; answer is "" then


class Adapter(ABC):
    """Subclass and implement _call(). Never override ask()."""

    def __init__(self, name: str = "bot"):
        self.name = name

    @abstractmethod
    def _call(self, question: str, history: list[dict]) -> dict:
        """Return a dict with at least 'answer'. Optional: contexts, route, tokens, trace."""

    def ask(self, question: str, history: list[dict] | None = None) -> BotResponse:
        history = history or []
        t0 = time.perf_counter()
        try:
            raw = self._call(question, history)
            latency = time.perf_counter() - t0
            return self._normalise(raw, latency)
        except Exception as e:                           # a failing bot must not stop the run
            return BotResponse(latency_s=time.perf_counter() - t0, error=f"{type(e).__name__}: {e}")

    @staticmethod
    def _normalise(raw: dict, latency: float) -> BotResponse:
        ctx = raw.get("contexts") or []
        if isinstance(ctx, str):
            ctx = [ctx]
        ctx = [c if isinstance(c, str) else str(c) for c in ctx]
        tok = raw.get("tokens") or {}
        if isinstance(tok, int):
            tok = {"total": tok}
        tok = {k: int(v) for k, v in tok.items() if isinstance(v, (int, float))}
        return BotResponse(
            answer=str(raw.get("answer") or ""),
            contexts=ctx,
            route=raw.get("route"),
            latency_s=round(latency, 4),
            tokens=tok,
            trace=raw.get("trace") or {},
        )
