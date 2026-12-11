"""Small-talk gate: answers greetings, thanks, "who are you?" etc. WITHOUT calling the language model.

How it works (similarity ranking):
  1. The message is normalised (lower case, no punctuation, "hiiii" -> "hii").
  2. It is compared with every example sentence in data/small_talk.json.
  3. The best-scoring intent wins. If its score is >= the threshold, the canned reply is returned
     (route = "small_talk", no tokens used). Otherwise the message goes on to the language model.

Two similarity back-ends (config.yaml -> small_talk.backend):
  ngram  character n-gram TF-IDF cosine. No extra packages, tolerant to typos. Default fallback.
  embed  sentence-transformers (all-MiniLM-L6-v2) on the CPU, so it never takes GPU memory from Phi-4-mini.
  auto   embed if sentence-transformers is installed, otherwise ngram.
Each back-end has its own threshold because their score scales differ. Check them with
scripts/test_small_talk.py before relying on them.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import unicodedata
import zlib
from collections import Counter
from pathlib import Path

log = logging.getLogger("small_talk")

FINE_TUNING_DIR = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "enabled": True,
    "backend": "auto",                    # auto | ngram | embed
    "bank_file": "data/small_talk.json",
    "threshold_ngram": 0.66,
    "threshold_embed": 0.72,
    "embed_model": "sentence-transformers/all-MiniLM-L6-v2",
    "max_words": 12,                      # longer messages are never small talk
}


def normalize(text: str, squeeze: int = 2) -> str:
    """lower case, no punctuation; runs of 3+ equal letters are cut to `squeeze` (hiiiii -> hii / hi)."""
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = t.replace("’", "'").replace("'", "")           # what's -> whats, i'm -> im
    t = re.sub(r"[^a-z0-9\s]", " ", t)                       # punctuation, emojis
    t = re.sub(r"(.)\1{2,}", lambda m: m.group(1) * squeeze, t)
    return re.sub(r"\s+", " ", t).strip()


def _has_unknown_term(raw: str, vocab: set) -> bool:
    """True if the message names something the small-talk bank has never seen and that looks like a proper
    name, acronym or number (RAG, BLEU, WMT, Transformer, 2014...). "What can RAG do?" is a document question
    even though it looks like "what can you do". The first word is ignored (sentences start with a capital)."""
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’-]*", unicodedata.normalize("NFKC", raw or ""))
    for i, tok in enumerate(toks):
        key = normalize(tok)
        if not key or all(w in vocab for w in key.split()):
            continue
        if any(ch.isdigit() for ch in tok) or (len(tok) >= 2 and tok.isupper()) or (i > 0 and tok[0].isupper() and tok != "I"):
            return True
    return False


def _grams(text: str, n_lo: int = 2, n_hi: int = 4) -> Counter:
    c = Counter()
    for w in text.split():
        padded = f" {w} "
        for n in range(n_lo, n_hi + 1):
            for i in range(len(padded) - n + 1):
                c["c:" + padded[i:i + n]] += 1
        c["w:" + w] += 2                                      # whole words count extra
    return c


class _NgramIndex:
    """TF-IDF over character n-grams. Grams the bank has never seen still count in the query's norm,
    so a long, unrelated message gets a low cosine instead of matching on a few shared letters."""

    name = "ngram"

    def __init__(self, texts: list[str]):
        docs = [_grams(t) for t in texts]
        n = len(docs)
        df = Counter()
        for d in docs:
            df.update(d.keys())
        self.idf = {g: math.log((1 + n) / (1 + k)) + 1.0 for g, k in df.items()}
        self.unseen_idf = math.log(1 + n) + 1.0
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, counts: Counter) -> tuple[dict, float]:
        v = {g: (1 + math.log(c)) * self.idf.get(g, self.unseen_idf) for g, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return v, norm

    def scores(self, text: str) -> list[float]:
        q, qn = self._vec(_grams(text))
        out = []
        for v, vn in self.vecs:
            dot = sum(w * v[g] for g, w in q.items() if g in v)
            out.append(dot / (qn * vn))
        return out


class _EmbedIndex:
    name = "embed"

    def __init__(self, texts: list[str], model_name: str):
        from sentence_transformers import SentenceTransformer   # imported lazily: optional dependency
        self.model = SentenceTransformer(model_name, device="cpu")   # CPU on purpose: the GPU belongs to the SLM
        self.bank = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def scores(self, text: str) -> list[float]:
        q = self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        return [float(x) for x in self.bank @ q]


def load_settings(config_path=None) -> dict:
    cfg = dict(DEFAULTS)
    path = Path(config_path or FINE_TUNING_DIR / "config.yaml")
    try:
        import yaml
        if path.exists():
            cfg.update((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("small_talk") or {})
    except Exception as e:                                           # a broken config must not stop the server
        log.warning("could not read small_talk settings from %s: %s", path, e)
    if os.getenv("SMALL_TALK") is not None:                          # SMALL_TALK=0 switches the gate off
        cfg["enabled"] = os.getenv("SMALL_TALK").strip().lower() not in ("0", "false", "no", "off", "")
    if os.getenv("SMALL_TALK_BACKEND"):
        cfg["backend"] = os.getenv("SMALL_TALK_BACKEND").strip().lower()
    return cfg


class SmallTalk:
    def __init__(self, settings: dict | None = None, bank: dict | None = None):
        self.cfg = {**DEFAULTS, **(settings or {})}
        if bank is None:
            p = Path(self.cfg["bank_file"])
            if not p.is_absolute():
                p = FINE_TUNING_DIR / p
            bank = json.loads(p.read_text(encoding="utf-8"))
        self.intents = bank["intents"]
        self.texts, self.owner = [], []                     # normalised example sentences and the intent each belongs to
        for name, spec in self.intents.items():
            for ex in spec["examples"]:
                n = normalize(ex)
                if n:
                    self.texts.append(n)
                    self.owner.append(name)
            if not spec.get("replies"):
                raise ValueError(f"small-talk intent '{name}' has no replies")
        self.vocab = {w for t in self.texts for w in t.split()}
        self.index = self._build_index()
        self.threshold = float(self.cfg["threshold_embed"] if self.index.name == "embed" else self.cfg["threshold_ngram"])
        log.info("small talk ready: %d intents, %d examples, backend=%s, threshold=%.2f",
                 len(self.intents), len(self.texts), self.index.name, self.threshold)

    def _build_index(self):
        backend = str(self.cfg["backend"]).lower()
        if backend in ("auto", "embed"):
            try:
                return _EmbedIndex(self.texts, self.cfg["embed_model"])
            except Exception as e:
                if backend == "embed":
                    raise
                log.warning("sentence-transformers not usable (%s); small talk uses the n-gram matcher", e)
        return _NgramIndex(self.texts)

    # ------------------------------------------------------------------ matching
    def rank(self, question: str, top: int = 3) -> list[dict]:
        """Best score per intent, highest first (used by the test script)."""
        variants = list(dict.fromkeys(v for v in (normalize(question, 2), normalize(question, 1)) if v))
        if not variants:
            return []
        best = {}
        for q in variants:                                  # "heyyy" is tried as "heyy" and as "hey"
            for sc, name, ex in zip(self.index.scores(q), self.owner, self.texts):
                if name not in best or sc > best[name][0]:
                    best[name] = (sc, ex)
        rows = [{"intent": n, "score": round(s, 3), "example": e} for n, (s, e) in best.items()]
        return sorted(rows, key=lambda r: -r["score"])[:top]

    def match(self, question: str) -> dict | None:
        """Return {intent, score, example, reply} or None when the message is not small talk."""
        if not self.cfg["enabled"]:
            return None
        q = normalize(question)
        if not q or len(q.split()) > int(self.cfg["max_words"]):
            return None
        if _has_unknown_term(question, self.vocab):          # names / acronyms / numbers -> a real question
            return None
        top = self.rank(question, top=1)
        if not top or top[0]["score"] < self.threshold:
            return None
        hit = top[0]
        replies = self.intents[hit["intent"]]["replies"]
        hit["reply"] = replies[zlib.crc32(q.encode()) % len(replies)]      # deterministic choice
        return hit

    def answer(self, question: str) -> dict | None:
        """Full /ask response (common format) or None if the message should go to the model."""
        t0 = time.perf_counter()
        hit = self.match(question)
        if hit is None:
            return None
        from common.interface import make_response
        log.info("small talk: intent=%s score=%.2f", hit["intent"], hit["score"])
        return make_response(answer=hit["reply"], latency_s=round(time.perf_counter() - t0, 4),
                             tokens_in=0, tokens_out=0, contexts=[], route="small_talk", trace=[])
