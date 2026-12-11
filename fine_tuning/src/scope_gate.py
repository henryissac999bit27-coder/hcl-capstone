"""Topic gate: refuses questions that are clearly NOT about the documents, BEFORE the language model is called.

Why: the fine-tuned model has no built-in sense of "this is outside my documents". Asked "what is todays temperature" or
"what is the crowd in sabarimala" it simply makes an answer up ("18 C", "5 lakhs"). Fine-tuning on 6.8% abstention examples
about *in-topic* missing details does not teach it to refuse *off-topic* questions.

How (no model, no GPU, no retrieval of passages): the words of the documents (data/chunks.jsonl, plus the training questions)
form a vocabulary. A question's content words (stop-words removed) are checked against it. If fewer than `threshold` of them
occur in at least `min_df` places of the documents, the question is off-topic and gets the standard refusal
"I could not find this in the documents." (route "out_of_scope", 0 tokens).
Messages with no content words ("what about it?", "and in German?" -> 'german' is known) are never blocked.

Two checks: (1) too few known words; (2) a short question that contains an everyday-topic word (sports, cricket, recipe, capital ... see OFF_WORDS).
Honest limits: it catches questions built from words the papers never use (weather, places, food ...). It cannot catch an
off-topic question made only of words that also occur in the papers ("how many calories are in an apple"). The second layer is to
train refusals into the next fine-tune. Check with scripts/test_scope_gate.py. Switch off: SCOPE_GATE=0 or scope_gate.enabled: false
(do this when measuring the bare model).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

FINE_TUNING_DIR = Path(__file__).resolve().parents[1]
REPLY = "I could not find this in the documents. I can answer questions about the research papers in my collection."

STOP = set("""a an the of to in on for and or is are was were be been being what which who whom whose how why when where does do did can
could would should will shall may might it its this that these those with by as at from about into than then there their they them
you your yours i me my mine we our us tell give show explain describe define list name mean means meant used use using uses between
over under per each any all some more most such also not no yes if so but has have had having one two please just get got let say
said like want need know often much many very really thing things way ways kind type""".split())


# Everyday topics that no paper in the collection is about. A SHORT question (at most 6 content words) containing one of these is off-topic
# even when the same word occurs somewhere in a paper ("sports" occurs 3 times in the documents). Words with an everyday AND a technical
# meaning (train, actor, weight, story, party ...) are deliberately NOT in the list. Add words here when you find new misses.
OFF_WORDS = set("""sport sports cricket football soccer tennis olympics movie movies music recipe recipes cook cooking biryani pizza cake
breakfast lunch dinner calories diet fitness workout gym weather forecast president minister election politics capital population
tokyo paris london india france america bangalore chennai delhi mumbai kolkata hyderabad hotel restaurant bitcoin crypto salary loan
passport horoscope celebrity richest festival diwali temple crowd joke jokes poem poems horoscope""".split())
SHORT_QUESTION_WORDS = 6


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP and len(w) > 1]


def load_settings(config_path=None) -> dict:
    cfg = {"enabled": True, "threshold": 0.6, "min_df": 2, "chunks_file": "data/chunks.jsonl", "qa_file": "data/qa_filtered.jsonl"}
    path = Path(config_path or FINE_TUNING_DIR / "config.yaml")
    try:
        import yaml
        if path.exists():
            cfg.update((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("scope_gate") or {})
    except Exception:
        pass
    if os.getenv("SCOPE_GATE") is not None:
        cfg["enabled"] = os.getenv("SCOPE_GATE").strip().lower() not in ("0", "false", "no", "off", "")
    return cfg


def _read_texts(path: Path, key: str) -> list[str]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(str(json.loads(line).get(key, "")))
            except ValueError:
                pass
    return out


class ScopeGate:
    def __init__(self, settings: dict | None = None, texts: list[str] | None = None):
        self.cfg = {**load_settings(), **(settings or {})}
        self.enabled = bool(self.cfg["enabled"])
        self.threshold = float(self.cfg["threshold"])
        self.min_df = int(self.cfg["min_df"])
        if texts is None:
            base = FINE_TUNING_DIR
            chunks, qa = Path(self.cfg["chunks_file"]), Path(self.cfg["qa_file"])
            chunks, qa = (p if p.is_absolute() else base / p for p in (chunks, qa))
            texts = _read_texts(chunks, "text") + _read_texts(qa, "question") + _read_texts(qa, "answer")
        self.df = Counter(w for t in texts for w in set(tokens(t)))       # in how many texts does each word occur
        self.ready = len(texts) >= 50                                      # no data files = gate stays off instead of blocking everything

    def coverage(self, question: str, own: set | None = None) -> float:
        """Share of the question's content words that are known. `own` = words to discount once (testing only: the question's own
        entry in the vocabulary, so that a dataset question is not judged by itself)."""
        ws = set(tokens(question))
        if not ws:
            return 1.0
        own = own or set()
        return sum(1 for w in ws if self.df.get(w, 0) - (1 if w in own else 0) >= self.min_df) / len(ws)

    def check(self, question: str) -> dict | None:
        """{coverage, reply} if the question is off-topic, else None."""
        if not (self.enabled and self.ready):
            return None
        cov = self.coverage(question)
        if cov < self.threshold:
            return {"coverage": round(cov, 2), "reply": REPLY}
        ws = set(tokens(question))
        if ws & OFF_WORDS and len(ws) <= SHORT_QUESTION_WORDS:           # short question about an everyday topic
            return {"coverage": round(cov, 2), "reply": REPLY, "everyday_topic": sorted(ws & OFF_WORDS)}
        return None

    def response(self, hit: dict, started: float) -> dict:
        from common.interface import make_response
        return make_response(answer=hit["reply"], latency_s=round(time.perf_counter() - started, 4),
                             tokens_in=0, tokens_out=0, contexts=[], route="out_of_scope", trace=[])
