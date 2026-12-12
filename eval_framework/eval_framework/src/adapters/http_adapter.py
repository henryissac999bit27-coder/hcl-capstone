"""Call any chatbot that exposes an HTTP endpoint, driven purely by config.

Config example (see config.example.yaml):
  type: http
  url: http://localhost:8000/ask
  headers: {Authorization: "Bearer ${BOT_API_KEY}"}
  request: {question: "{question}", history: "{history}"}   # "{history}" is replaced by the list itself
  response: {answer: answer, contexts: contexts, route: route, tokens: usage.total_tokens}
  contexts_text_key: text      # if contexts are objects, which key holds the text
  route_map: {hybrid: retrieve} # optional: rename the bot's route values to ours
"""
from __future__ import annotations
import os, re, time
import requests
from .base import Adapter


def _expand_env(v):
    if isinstance(v, str):
        return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), v)
    if isinstance(v, dict):
        return {k: _expand_env(x) for k, x in v.items()}
    return v


def _dig(obj, path):
    """'a.b.0.c' -> obj['a']['b'][0]['c']; returns None if anything is missing."""
    for part in str(path).split("."):
        if obj is None:
            return None
        if isinstance(obj, list):
            try: obj = obj[int(part)]
            except (ValueError, IndexError): return None
        elif isinstance(obj, dict):
            obj = obj.get(part)
        else:
            return None
    return obj


def _fill(template, question, history):
    if isinstance(template, str):
        if template == "{history}": return history
        if template == "{question}": return question
        return template.replace("{question}", question)
    if isinstance(template, dict):
        return {k: _fill(v, question, history) for k, v in template.items()}
    if isinstance(template, list):
        return [_fill(v, question, history) for v in template]
    return template


class HttpAdapter(Adapter):
    def __init__(self, url, name="http_bot", method="POST", headers=None, request=None, response=None,
                 contexts_text_key=None, timeout=60, retries=2, backoff=1.5, route_map=None, **_):
        super().__init__(name)
        self.url, self.method = url, method.upper()
        self.headers = _expand_env(headers or {})
        self.request = request or {"question": "{question}", "history": "{history}"}
        self.response = response or {"answer": "answer", "contexts": "contexts", "route": "route", "tokens": "tokens"}
        self.ctx_key, self.timeout, self.retries, self.backoff = contexts_text_key, timeout, retries, backoff
        self.route_map = route_map or {}

    def _call(self, question, history):
        body = _fill(self.request, question, history)
        last = None
        for attempt in range(self.retries + 1):
            try:
                r = requests.request(self.method, self.url, headers=self.headers, timeout=self.timeout,
                                     **({"json": body} if self.method != "GET" else {"params": body}))
                if r.status_code >= 500 or r.status_code == 429:
                    raise RuntimeError(f"HTTP {r.status_code}")
                r.raise_for_status()
                data = r.json()
                break
            except Exception as e:                      # retry transient failures only
                last = e
                if attempt == self.retries: raise
                time.sleep(self.backoff ** attempt)
        out = {k: _dig(data, p) for k, p in self.response.items()}
        ctx = out.get("contexts") or []
        if self.ctx_key and isinstance(ctx, list):
            ctx = [c.get(self.ctx_key, "") if isinstance(c, dict) else c for c in ctx]
        out["contexts"] = ctx
        if out.get("route") in self.route_map:
            out["route"] = self.route_map[out["route"]]
        out["trace"] = {"raw": data} if out.get("trace") is None else out["trace"]
        return out
