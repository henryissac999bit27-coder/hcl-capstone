"""Talk to the Azure model that acts as the judge.

Reads three settings from a private .env file (never put the key in code):
  AZURE_OPENAI_ENDPOINT    e.g. https://xxx.services.ai.azure.com/openai/v1/responses
  AZURE_OPENAI_KEY
  AZURE_OPENAI_DEPLOYMENT  e.g. gpt-5-mini
"""
from __future__ import annotations
import os, time
import requests


def load_env(start=None):
    """Find a .env file in this folder or any parent and load its KEY=value lines."""
    d = os.path.abspath(start or os.path.dirname(__file__))
    while True:
        p = os.path.join(d, ".env")
        if os.path.isfile(p):
            for line in open(p, encoding="utf-8-sig"):
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            return p
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _responses_url(endpoint: str) -> str:
    e = endpoint.rstrip("/")
    if e.endswith("/responses"):
        return e
    if e.endswith("/openai/v1"):
        return e + "/responses"
    return e + "/openai/v1/responses"


def extract_text(data: dict) -> str:
    """Pull the written answer out of a Responses-API reply."""
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    parts = []
    for item in data.get("output", []) or []:
        if item.get("type") == "message":
            for c in item.get("content", []) or []:
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    parts.append(c["text"])
    return "".join(parts)


class AzureJudgeClient:
    def __init__(self, endpoint=None, key=None, deployment=None, timeout=120, retries=3, effort="low"):
        load_env()
        self.url = _responses_url(endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT", ""))
        self.key = key or os.environ.get("AZURE_OPENAI_KEY", "")
        self.deployment = deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "")
        if not (self.url.startswith("http") and self.key and self.deployment):
            raise RuntimeError("Missing AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_KEY / AZURE_OPENAI_DEPLOYMENT in .env")
        self.timeout, self.retries, self.effort = timeout, retries, effort

    def ask(self, prompt: str, instructions: str | None = None, max_output_tokens=2000) -> dict:
        body = {"model": self.deployment, "input": prompt, "max_output_tokens": max_output_tokens,
                "reasoning": {"effort": self.effort}}
        if instructions:
            body["instructions"] = instructions
        headers = {"api-key": self.key, "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        last = None
        for attempt in range(self.retries):
            try:
                r = requests.post(self.url, json=body, headers=headers, timeout=self.timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                if r.status_code >= 400:
                    raise ValueError(f"HTTP {r.status_code}: {r.text[:400]}")   # bad key/URL: do not retry
                data = r.json()
                usage = data.get("usage") or {}
                return {"text": extract_text(data), "tokens": usage.get("total_tokens"), "raw": data}
            except ValueError:
                raise
            except Exception as e:
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Azure call failed after {self.retries} tries: {last}")
