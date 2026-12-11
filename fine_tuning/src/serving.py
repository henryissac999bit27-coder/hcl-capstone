"""Model registry for the API: loads the systems once and serializes calls per model
(Hugging Face generate() is not thread-safe, so each model has its own lock)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .memory import trim_history


class SystemNotLoaded(Exception):
    pass


def adapter_info(adapter_path) -> dict:
    """Which adapter is this? (read from the train_summary.json that training saved next to the adapter)"""
    p = Path(adapter_path)
    info = {"adapter_path": str(p)}
    f = p / "train_summary.json"
    if f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        info.update(run_name=d.get("run_name"), epochs=d.get("epochs_planned"), kept_checkpoint=d.get("kept_checkpoint"),
                    dataset_version=d.get("dataset_version"), base_revision=d.get("base_revision"))
    return info


class MockAnswerer:
    """SERVE=mock: no model, no GPU. Lets the UI be built and tested on any laptop."""

    def answer(self, question: str, history=None) -> dict:
        from common.interface import make_response
        text = f"[mock reply, no model loaded] You asked: {question}"
        return make_response(answer=text, latency_s=0.0, tokens_in=0, tokens_out=0, contexts=[], route=None, trace=[])


class Registry:
    def __init__(self, small_talk=None, guard=None, scope=None, router=None):
        self.slots = {}                      # name -> (answerer, lock)
        self.info = {}                       # name -> description shown by /health
        self.small_talk = small_talk         # src.small_talk.SmallTalk or None
        self.guard = guard                   # src.guard.Guard or None
        self.scope = scope                   # src.scope_gate.ScopeGate or None
        self.router = router                 # src.topic_router.TopicRouter (an LLM decides in-domain / off-topic) or None

    def add(self, name: str, bot, info=None) -> None:
        self.slots[name] = (bot, threading.Lock())
        self.info[name] = info or {}

    def names(self) -> list:
        return list(self.slots)

    def default(self):
        if "finetuned" in self.slots:
            return "finetuned"
        return next(iter(self.slots), None)

    def ask(self, name: str, question: str, history=None) -> dict:
        if name not in self.slots:
            raise SystemNotLoaded(f"system '{name}' is not loaded (loaded: {self.names() or 'none'})")
        started = time.perf_counter()
        if self.guard is not None:           # jailbreaks, prompt-extraction, harmful requests -> refused, the model is never called
            hit = self.guard.check_input(question)
            if hit is not None:
                return self.guard.input_response(hit, started)
        if self.small_talk is not None:      # greetings, thanks, "who are you?" -> instant reply, no model call, no lock
            quick = self.small_talk.answer(question)
            if quick is not None:
                return quick
        if self.scope is not None:           # clearly off-topic (weather, sports, places ...) -> standard refusal, the model is never called
            off = self.scope.check(question)
            if off is not None:
                return self.scope.response(off, started)
        if self.router is not None:          # an LLM judges the meaning: off-topic questions never reach our model (fails open on any error)
            out = self.router.check(question, history)
            if out is not None:
                return self.router.response(out, started)
        bot, lock = self.slots[name]
        with lock:
            res = bot.answer(question, trim_history(history))      # only the last MEMORY_TURNS exchanges reach the model
        if self.guard is not None:           # second layer: never let the system prompt come out in an answer
            system_prompt = getattr(getattr(bot, "llm", None), "default_system", "") or ""
            if self.guard.leaks_prompt(res.get("answer", ""), system_prompt):
                return self.guard.output_response(res)
        return res


def load_registry(serve: str = "both", config_path=None, adapter_path=None, answerer_cls=None, expect_run=None,
                  small_talk=None, guard=None, scope=None, router=None) -> Registry:
    """serve: 'both' | 'base' | 'finetuned' | 'mock'. The fine-tuned model needs the adapter folder.
    A 4 GB GPU holds ONE model: use 'finetuned' (or 'base') there, never 'both'. 'mock' loads no model (UI work).
    expect_run: refuse to start if the adapter was trained under a different run name (prevents serving the wrong one).
    small_talk: a src.small_talk.SmallTalk gate, checked before the model on every request (None = off).
    guard: a src.guard.Guard; refuses attacks before the model and blocks system-prompt leaks after it (None = off).
    scope: a src.scope_gate.ScopeGate; refuses clearly off-topic questions before the model (None = off).
    router: a src.topic_router.TopicRouter; an LLM refuses everything outside the documents' domain before the model (None = off)."""
    reg = Registry(small_talk=small_talk, guard=guard, scope=scope, router=router)
    if serve == "mock":
        reg.add("finetuned", MockAnswerer(), {"model": "mock (no model loaded)"})
        return reg
    if answerer_cls is None:
        from .inference import Answerer as answerer_cls
    if serve in ("both", "base"):
        reg.add("base", answerer_cls(config_path=config_path), {"model": "microsoft/Phi-4-mini-instruct (no adapter)"})
    if serve in ("both", "finetuned"):
        if not adapter_path:
            raise ValueError("ADAPTER_PATH is required to serve the fine-tuned model")
        if not (Path(adapter_path) / "adapter_config.json").exists():
            raise FileNotFoundError(f"no adapter_config.json in {adapter_path}")
        info = adapter_info(adapter_path)
        if expect_run and info.get("run_name") != expect_run:
            raise ValueError(f"WRONG ADAPTER: expected run '{expect_run}' but {adapter_path} is '{info.get('run_name')}'")
        reg.add("finetuned", answerer_cls(config_path=config_path, adapter_path=str(adapter_path)), info)
    if not reg.slots:
        raise ValueError("SERVE must be 'both', 'base' or 'finetuned'")
    return reg
