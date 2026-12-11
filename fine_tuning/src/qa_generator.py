"""QA generator: ask an LLM API for question-answer pairs, ONE call per chunk.

Preparation work only (the SLM is NOT used here). Per chunk the call asks for N pairs, one per style
(factual, reworded, why/how, table, short, full-sentence); styles rotate between chunks so the dataset
is balanced. Prompt templates live in config.yaml. Every response is cached on disk, calls are paced and
retried, rows are appended to the output file as they arrive (safe to stop and restart), and the generator
model is stored in every row (note it in DECISIONS.md).
Works with Azure OpenAI and OpenAI-compatible providers (Groq, Gemini, OpenRouter) through plain `requests`.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from .utils import DiskCache, append_jsonl, get_logger, read_jsonl, stable_hash, stable_int

log = get_logger("qa_generator")


# ------------------------------------------------------------------------------- spending cap
class BudgetExceeded(Exception):
    """Raised before a request that would go past budget.max_cost_usd (stops the whole run)."""


_BUDGET = {"max_usd": None, "in": 0.0, "out": 0.0, "warn": 0.8, "file": None, "warned": False}
_USAGE_LOCK = threading.Lock()


def configure_budget(cfg: dict) -> None:
    """Call once at program start (main.py does). Without it nothing is tracked."""
    from .utils import resolve
    b = cfg.get("budget") or {}
    price = b.get("price_per_1m_tokens", {})
    _BUDGET.update(max_usd=b.get("max_cost_usd"), warn=b.get("warn_at_fraction", 0.8), warned=False,
                   file=resolve(cfg, cfg["paths"]["usage_file"]) if cfg["paths"].get("usage_file") else None)
    _BUDGET["in"], _BUDGET["out"] = float(price.get("input", 0)), float(price.get("output", 0))


def load_usage() -> dict:
    f = _BUDGET["file"]
    if f and Path(f).exists():
        return json.loads(Path(f).read_text(encoding="utf-8"))
    return {"calls": 0, "input_tokens": 0, "output_tokens": 0}


def spent_usd(u: dict | None = None) -> float:
    u = u or load_usage()
    return u["input_tokens"] / 1e6 * _BUDGET["in"] + u["output_tokens"] / 1e6 * _BUDGET["out"]


def usage_summary() -> str:
    u = load_usage()
    mx = _BUDGET["max_usd"]
    return (f"API usage so far (all runs): {u['calls']} calls, {u['input_tokens']:,} input + {u['output_tokens']:,} output tokens "
            f"= about ${spent_usd(u):.2f}" + (f" of your ${mx} cap" if mx else ""))


def _check_budget() -> None:
    if not _BUDGET["max_usd"] or not _BUDGET["file"]:
        return
    with _USAGE_LOCK:
        spent = spent_usd()
    if spent >= _BUDGET["max_usd"]:
        raise BudgetExceeded(f"STOPPED: estimated spend ${spent:.2f} reached the cap of ${_BUDGET['max_usd']} "
                             f"(budget.max_cost_usd in config.yaml). Nothing is lost - finished work is cached. "
                             f"Check your real credit in the Azure portal before raising the cap.")
    if spent >= _BUDGET["warn"] * _BUDGET["max_usd"] and not _BUDGET["warned"]:
        _BUDGET["warned"] = True
        log.warning("budget warning: about $%.2f of the $%s cap is used", spent, _BUDGET["max_usd"])


def _record_usage(usage: dict | None) -> None:
    f = _BUDGET["file"]
    if not f:
        return
    usage = usage or {}
    with _USAGE_LOCK:
        u = load_usage()
        u["calls"] += 1
        u["input_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
        u["output_tokens"] += int(usage.get("completion_tokens", 0) or 0)   # includes reasoning tokens (billed as output)
        Path(f).parent.mkdir(parents=True, exist_ok=True)
        Path(f).write_text(json.dumps(u, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------- API client
class FreeLLMAPI:
    """Chat client for Azure OpenAI (type: azure) and OpenAI-compatible providers (groq / gemini / openrouter)."""

    def __init__(self, provider_cfg: dict, cache_dir, min_interval_s: float = 2.0, max_retries: int = 6):
        env = provider_cfg["api_key_env"]
        self.api_key = os.getenv(env, "")
        if not self.api_key:
            raise RuntimeError(f"Missing API key: put {env}=... in your .env file (next to README.md)")
        self.azure = provider_cfg.get("type") == "azure"
        self.extra = provider_cfg.get("extra_params", {}) or {}
        self.send_temperature = provider_cfg.get("send_temperature", True)
        if self.azure:
            ep, dep = provider_cfg["endpoint"].rstrip("/"), provider_cfg["deployment"]
            if "YOUR-" in ep or "YOUR-" in dep:
                raise RuntimeError("Fill endpoint and deployment under providers.azure in config.yaml")
            ver = str(provider_cfg.get("api_version", "v1"))
            self.model, self.base_url = dep, ep
            self.url = (f"{ep}/openai/v1/chat/completions" if ver == "v1"
                        else f"{ep}/openai/deployments/{dep}/chat/completions?api-version={ver}")
            self.headers = {"api-key": self.api_key}
            self.send_model = ver == "v1"          # v1 API wants model=<deployment name> in the body
            self.token_param = provider_cfg.get("token_param", "max_completion_tokens")
        else:
            self.base_url = provider_cfg["base_url"].rstrip("/")
            self.model = provider_cfg["model"]
            self.url = f"{self.base_url}/chat/completions"
            self.headers = {"Authorization": f"Bearer {self.api_key}"}
            self.send_model = True
            self.token_param = provider_cfg.get("token_param", "max_tokens")
        self.cache = DiskCache(cache_dir)
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self._last = 0.0
        self._lock = threading.Lock()

    def _pace(self):
        with self._lock:                            # request STARTS are spaced, even across threads
            wait = self.min_interval_s - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def _payload(self, messages, temperature, max_tokens) -> dict:
        body = {"messages": messages, self.token_param: max_tokens}
        if self.send_model:
            body["model"] = self.model
        if self.send_temperature:
            body["temperature"] = temperature
        body.update(self.extra)
        return body

    def chat(self, messages: list, temperature: float = 0.3, max_tokens: int = 2000, cache_key=None) -> str:
        key = cache_key or stable_hash(self.model, messages, temperature, max_tokens, self.extra)   # temperature in the key even if not sent: --gaps must not replay the cache
        hit = self.cache.get(key)
        if hit is not None:
            return hit["text"]
        for attempt in range(self.max_retries):
            _check_budget()
            self._pace()
            try:
                r = requests.post(self.url, headers=self.headers,
                                  json=self._payload(messages, temperature, max_tokens), timeout=180)
            except requests.RequestException as e:
                log.warning("network error (%s), retry %d", e, attempt + 1)
                time.sleep(min(5 * 2 ** attempt, 60))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                try:
                    delay = float(r.headers.get("retry-after", 0)) + 1
                except ValueError:
                    delay = 0
                delay = min(max(delay, 5 * 2 ** attempt), 120)
                log.warning("HTTP %s, waiting %.0fs (retry %d)", r.status_code, delay, attempt + 1)
                time.sleep(delay)
                continue
            if r.status_code == 400 and "content_filter" in r.text:
                log.warning("blocked by the provider's content filter - skipping this call")
                self.cache.set(key, {"text": "[]", "model": self.model})
                return "[]"
            if not r.ok:
                raise RuntimeError(f"HTTP {r.status_code} from {self.url} (model={self.model}): {r.text[:400]}")
            body = r.json()
            _record_usage(body.get("usage"))                    # billed even if the reply turns out empty
            text = body["choices"][0]["message"].get("content") or ""
            if not text.strip():
                log.warning("empty reply (reasoning may have used all max_tokens) - not cached")
                continue
            self.cache.set(key, {"text": text, "model": self.model})
            return text
        raise RuntimeError("API call failed after retries (rate limit?) - run the step again to continue")


def build_api(qa_cfg: dict, cache_dir) -> FreeLLMAPI:
    return FreeLLMAPI(qa_cfg["providers"][qa_cfg["provider"]], cache_dir, qa_cfg.get("min_interval_s", 2.0))


IMAGE_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}      # what the vision API accepts


def describe_image(api: FreeLLMAPI, blob: bytes, content_type: str, prompt: str, max_tokens: int = 2000,
                   detail: str = "high") -> str:
    """Send one image (slide / figure) to the vision model; returns the transcription + description.
    Cached by image hash, so re-running never pays twice."""
    import base64
    import hashlib
    b64 = base64.b64encode(blob).decode()
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:{content_type};base64,{b64}", "detail": detail}}]}]
    key = stable_hash("image", api.model, hashlib.sha256(blob).hexdigest(), prompt, max_tokens, detail)
    return api.chat(msgs, 0.0, max_tokens, cache_key=key).strip()


# --------------------------------------------------------------------------------- helpers
def render(template: str, **kw) -> str:
    """Fill {placeholders}; plain replace so JSON braces in templates are safe."""
    for k, v in kw.items():
        template = template.replace("{" + k + "}", str(v))
    return template.strip()


def parse_json_list(text: str) -> list:
    """Robust: the model may add words, <think> blocks or ``` fences around the JSON list."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def parse_qa_json(text: str) -> list:
    out = []
    for d in parse_json_list(text):
        if isinstance(d, dict) and str(d.get("question", "")).strip() and str(d.get("answer", "")).strip():
            out.append({"question": str(d["question"]).strip(), "answer": str(d["answer"]).strip(),
                        "style": str(d.get("style", "")).strip()})
    return out


_SKIP_TITLES = {"bibliography", "references", "reference", "thank you", "thanks", "questions", "agenda", "outline",
                "contents", "table of contents", "acknowledgements", "acknowledgments", "conclusion and questions"}


def doc_contexts(chunks: list) -> dict:
    """First ~300 characters of every document (title area) - lets the model name the paper/system in its questions."""
    ctx = {}
    for c in chunks:
        if c["source_doc"] not in ctx:
            ctx[c["source_doc"]] = " ".join(c["text"].split())[:300]
    return ctx


def is_low_value(chunk: dict) -> bool:
    """Heuristic: bibliography / reference-list chunks are useless for QA."""
    t = chunk["text"]
    if t.lstrip().lower().startswith(("references", "bibliography")):
        return True
    title = re.sub(r"[^a-z ]", "", (chunk.get("section_path") or "").lower()).strip()
    if title in _SKIP_TITLES:                           # bibliography / thank-you / agenda slides and sections
        return True
    cites = (len(re.findall(r"\b(19|20)\d\d\b", t)) + t.count("et al") + t.count("arXiv preprint")
             + t.count("In Proceedings") + t.count("Proceedings of") + t.count("Journal of"))
    return cites >= 6 and len(t) < 2500


def usable_chunks(chunks: list, qa_cfg: dict) -> list:
    """Chunks worth generating from: text/table, not references, not tiny."""
    mn = qa_cfg.get("min_chunk_chars", 150)
    return [c for c in chunks if c["type"] in ("text", "table") and not is_low_value(c)
            and len(c["text"]) >= (60 if c["type"] == "table" else mn)]


def sample_per_doc(chunks: list, n: int) -> list:
    """n evenly spaced chunks from EACH document (so every file is represented in a test run)."""
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["source_doc"], []).append(c)
    out = []
    for items in by_doc.values():
        step = max(len(items) / n, 1)
        out += [items[int(i * step)] for i in range(min(n, len(items)))]
    return out


def pairs_wanted(chunk: dict, qa_cfg: dict) -> int:
    return max(1, min(qa_cfg.get("max_pairs_per_chunk", 4), len(chunk["text"]) // qa_cfg.get("chars_per_pair", 350)))


def select_styles(chunk: dict, n: int, styles: list) -> list:
    """Deterministic rotation: neighbouring chunks get different styles; tables always get the table style first."""
    ok = [s for s in styles if chunk["type"] in s["applies_to"]]
    if not ok:
        return []
    start = stable_int(chunk["chunk_id"]) % len(ok)
    order = ok[start:] + ok[:start]
    if chunk["type"] == "table":
        order = [s for s in ok if s["name"] == "table"] + [s for s in order if s["name"] != "table"]
    return order[:min(n, len(ok))]


def section_of(chunk: dict) -> str:
    return chunk.get("section_path") or chunk.get("location", "")


def build_qa_messages(chunk: dict, chosen: list, cfg: dict, doc_context: str = "") -> list:
    plan = "\n".join(f"- {s['name']}: {s['instruction']}" for s in chosen)
    user = render(cfg["prompts"]["qa_user"], source_file=chunk["source_doc"], section=section_of(chunk),
                  passage=chunk["text"], n=len(chosen), style_plan=plan, doc_context=doc_context or "(not available)")
    return [{"role": "system", "content": cfg["prompts"]["qa_system"].strip()}, {"role": "user", "content": user}]


def generate_for_chunk(api: FreeLLMAPI, chunk: dict, cfg: dict, temperature: float, doc_context: str = "") -> list:
    qa_cfg = cfg["qa_generation"]
    chosen = select_styles(chunk, pairs_wanted(chunk, qa_cfg), qa_cfg["styles"])
    if not chosen:
        return []
    raw = api.chat(build_qa_messages(chunk, chosen, cfg, doc_context), temperature, qa_cfg["max_tokens"])
    pairs = parse_qa_json(raw)
    if not pairs:
        log.warning("no valid pairs: %s", chunk["chunk_id"])
    names = [s["name"] for s in chosen]
    rows = []
    for i, p in enumerate(pairs):
        style = p["style"] if p["style"] in names else (names[i] if i < len(names) else "unknown")
        rows.append({"question": p["question"], "answer": p["answer"], "style": style, "abstain": False,
                     "chunk_id": chunk["chunk_id"], "chunk_type": chunk["type"], "source_doc": chunk["source_doc"],
                     "location": chunk["location"], "section_path": chunk.get("section_path", ""),
                     "generator_model": f"{qa_cfg['provider']}:{api.model}"})
    return rows


# ----------------------------------------------------------------------------- main routine
def run_generation(chunks: list, cfg: dict, cache_dir, out_path, max_chunks=None, per_doc=None,
                   gaps=False, fresh=False) -> int:
    """Appends to out_path chunk by chunk; chunks already in the file are skipped (resumable).
    gaps=True: retry only chunks that have NO pair yet, with a higher temperature (different questions)."""
    qa_cfg = cfg["qa_generation"]
    out_path = Path(out_path)
    if fresh and out_path.exists():
        out_path.unlink()
    existing = read_jsonl(out_path)
    done = {r["chunk_id"] for r in existing}

    usable = usable_chunks(chunks, qa_cfg)
    log.info("%d chunks in total, %d usable (references / tiny chunks skipped)", len(chunks), len(usable))
    todo = sample_per_doc(usable, per_doc) if per_doc else usable
    if max_chunks:
        todo = todo[:max_chunks]
    todo = [c for c in todo if c["chunk_id"] not in done]
    temperature = qa_cfg["gap_temperature"] if gaps else qa_cfg["temperature"]
    if not todo:
        log.info("nothing to do - every selected chunk already has pairs (use --fresh to start over)")
        return 0
    log.info("generating for %d chunks (%d already done) with %s, concurrency %d",
             len(todo), len(done), qa_cfg["provider"], qa_cfg.get("concurrency", 1))

    api = build_api(qa_cfg, cache_dir)
    ctx = doc_contexts(chunks)
    total, finished = 0, 0
    with ThreadPoolExecutor(max_workers=max(1, int(qa_cfg.get("concurrency", 1)))) as pool:
        futures = {pool.submit(generate_for_chunk, api, c, cfg, temperature, ctx.get(c["source_doc"], "")): c for c in todo}
        try:
            for fut in as_completed(futures):
                try:
                    rows = fut.result()
                except RuntimeError as e:
                    if str(e).startswith("HTTP"):
                        raise                       # wrong key / endpoint / deployment: stop now
                    log.warning("skipped %s: %s", futures[fut]["chunk_id"], e)
                    continue
                append_jsonl(out_path, rows)
                total += len(rows)
                finished += 1
                if finished % 10 == 0 or finished == len(todo):
                    log.info("chunks done: %d/%d  new pairs: %d", finished, len(todo), total)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return total


# ----------------------------------------------------------------------------- abstention
_STOP = {"the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "how", "what", "which", "did",
         "does", "has", "have", "its", "their", "than", "then", "into", "used", "using", "use", "about", "when",
         "where", "while", "also", "can", "could", "would", "should", "any", "per", "between", "over", "each"}


def content_tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 3 and t not in _STOP}


def detail_is_missing(detail: str, chunk_token_sets: list, max_overlap: float) -> bool:
    """True if NO chunk in the whole corpus already contains most of the 'missing detail' words."""
    d = content_tokens(detail)
    if len(d) < 2:
        return False
    return all(len(d & ct) / len(d) < max_overlap for ct in chunk_token_sets)


def abstention_target(n_pairs: int, ratio: float) -> int:
    """Number of abstention rows so that they are `ratio` of the final dataset."""
    return int(round(n_pairs * ratio / (1 - ratio)))


def run_abstention(chunks: list, cfg: dict, cache_dir, out_path, n_target: int) -> int:
    """Generates questions the documents do NOT answer (answer = fixed refusal sentence).
    Safety net: a question is dropped if the corpus already contains most of its 'missing detail' words."""
    from .utils import write_jsonl
    qa_cfg, ab = cfg["qa_generation"], cfg["abstention"]
    pool = [c for c in usable_chunks(chunks, qa_cfg) if c["type"] == "text"]
    token_sets = [content_tokens(c["text"]) for c in chunks if c["type"] in ("text", "table")]
    # spread over documents: round-robin through the chunks of every document
    by_doc = {}
    for c in pool:
        by_doc.setdefault(c["source_doc"], []).append(c)
    order, i = [], 0
    docs = sorted(by_doc)
    while any(i < len(by_doc[d]) for d in docs):
        for d in docs:
            items = by_doc[d]
            if items:
                order.append(items[(stable_int(d) + i * 7) % len(items)])
        i += 1
        if i > 50:
            break
    api = build_api(qa_cfg, cache_dir)
    ctx = doc_contexts(chunks)
    rows, seen, tried = [], set(), 0
    for ch in order:
        if len(rows) >= n_target or tried > 6 * max(n_target, 1):
            break
        if ch["chunk_id"] in seen:
            continue
        seen.add(ch["chunk_id"])
        tried += 1
        user = render(cfg["prompts"]["abstain_user"], source_file=ch["source_doc"], section=section_of(ch),
                      passage=ch["text"], n=ab.get("questions_per_call", 2), doc_context=ctx.get(ch["source_doc"], ""))
        raw = api.chat([{"role": "system", "content": cfg["prompts"]["abstain_system"].strip()},
                        {"role": "user", "content": user}], qa_cfg["temperature"], qa_cfg["max_tokens"])
        for d in parse_json_list(raw):
            if not isinstance(d, dict) or not str(d.get("question", "")).strip():
                continue
            if not detail_is_missing(str(d.get("missing_detail", "")), token_sets, ab.get("max_detail_overlap", 0.6)):
                continue
            rows.append({"question": str(d["question"]).strip(), "answer": ab["answer"], "style": "abstention",
                         "abstain": True, "chunk_id": ch["chunk_id"], "chunk_type": ch["type"],
                         "source_doc": ch["source_doc"], "location": ch["location"],
                         "section_path": ch.get("section_path", ""), "missing_detail": str(d.get("missing_detail", "")),
                         "generator_model": f"{qa_cfg['provider']}:{api.model}"})
            break                                   # at most one per chunk -> spread over many chunks
        if len(rows) % 20 == 0 and rows:
            log.info("abstention questions: %d/%d", len(rows), n_target)
    write_jsonl(out_path, rows[:n_target])
    return len(rows[:n_target])
