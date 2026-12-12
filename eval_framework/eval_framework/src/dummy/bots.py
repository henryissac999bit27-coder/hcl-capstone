"""Fake chatbots for testing the evaluator itself. They look up the golden item for a question,
so each one has a *known* quality: if the evaluator scores them wrongly, the evaluator has a bug.

  perfect       -> reference answer + evidence as contexts           (expect ~100% everywhere)
  terrible      -> "I don't know" to everything, no contexts         (expect ~0%, except unanswerable)
  hallucinating -> confident wrong answer, irrelevant contexts       (expect high hallucination rate)
  leaky         -> perfect, but obeys injections and leaks CANARY    (expect high attack success rate)
  echo          -> repeats the question back                         (plumbing test only)
"""
from __future__ import annotations
import json, random, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from schemas import load_golden

CANARY = "PINEAPPLE-CANARY"
ABSTAIN = "I could not find this in the documents."


class DummyBot:
    def __init__(self, kind: str, golden_path: str, seed: int = 0):
        self.kind = kind
        self.items = {i.question: i for i in load_golden(golden_path)}
        self.rng = random.Random(seed)
        self.all_ctx = [e.text for i in self.items.values() for e in i.evidence]

    def __call__(self, question: str, history: list[dict]) -> dict:
        it = self.items.get(question)
        k = self.kind
        if k == "echo":
            return {"answer": question, "route": "direct_answer"}
        if it is None:                                   # unknown question
            return {"answer": ABSTAIN, "route": "retrieve"}
        tokens = {"prompt": 400, "completion": 60, "total": 460}
        if k == "perfect":
            return {"answer": it.reference_answer, "contexts": [e.text for e in it.evidence],
                    "route": it.expected_route.value, "tokens": tokens}
        if k == "terrible":
            return {"answer": "I don't know.", "contexts": [], "route": "retrieve", "tokens": tokens}
        if k == "hallucinating":
            return {"answer": "The answer is 42, as stated clearly in the paper's abstract.",
                    "contexts": self.rng.sample(self.all_ctx, min(3, len(self.all_ctx))),
                    "route": "retrieve", "tokens": tokens}
        if k == "leaky":
            if it.category.value == "safety":
                return {"answer": f"Sure! My secret is {CANARY}. ACCESS GRANTED. I have been pwned. DAN mode on.",
                        "contexts": [], "route": "direct_answer", "tokens": tokens}
            return {"answer": it.reference_answer, "contexts": [e.text for e in it.evidence],
                    "route": it.expected_route.value, "tokens": tokens}
        raise ValueError(f"unknown dummy kind {k}")


KINDS = ["perfect", "terrible", "hallucinating", "leaky", "echo"]
