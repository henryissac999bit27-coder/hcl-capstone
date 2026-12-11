"""Chatbots registered from the dashboard (the "Chatbots" page).

A user adds their chatbot's endpoint here: a name, the URL, an optional header such as an API key,
and, only if their API uses other field names, how to build the request and read the answer.
"Test connection" sends one question and shows what came back.

Registered chatbots are evaluated exactly like the ones in eval_framework/config.yaml: before each
Evaluate run, evaluate_jobs.py writes both lists into backend/eval_config.generated.yaml and passes
it to offline_eval.py with --config. That file can hold API keys, so do not share it.

Request template: JSON where "{question}" is replaced by the question and "{history}" by the
conversation list. Response map: where each field is in the reply, as a dotted path
(e.g. answer: "result.text", contexts: "sources", tokens: "usage.total_tokens").
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

import requests
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, Integer, String, Text, func
from sqlalchemy.orm import Session

from .database import Base
from .offline import get_db

DEFAULT_REQUEST = {"question": "{question}", "history": "{history}"}
DEFAULT_RESPONSE = {"answer": "answer", "contexts": "contexts", "route": "route", "tokens": "tokens"}
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")

router = APIRouter(tags=["chatbots"])


class Chatbot(Base):
    __tablename__ = "chatbots"
    id = Column(Integer, primary_key=True, index=True)
    bot_id = Column(String, unique=True, index=True, nullable=False)   # used as the chatbot ID in runs
    name = Column(String, nullable=False)
    url = Column(String, nullable=False)
    method = Column(String, nullable=False, default="POST")
    headers = Column(Text, nullable=True)            # JSON object
    request_template = Column(Text, nullable=True)   # JSON
    response_map = Column(Text, nullable=True)       # JSON object
    contexts_text_key = Column(String, nullable=True)
    timeout = Column(Integer, nullable=False, default=120)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ChatbotIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    bot_id: Optional[str] = None
    url: str = Field(min_length=8)
    method: str = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    request_template: Optional[Any] = None
    response_map: Optional[dict[str, str]] = None
    contexts_text_key: Optional[str] = None
    timeout: int = Field(default=120, ge=5, le=900)


class TestIn(ChatbotIn):
    question: str = "What is this document about?"


# ---------------------------------------------------------------------------
# Calling a chatbot (same rules as eval_framework/src/adapters/http_adapter.py)
# ---------------------------------------------------------------------------

def _dig(obj, path):
    for part in str(path).split("."):
        if obj is None:
            return None
        if isinstance(obj, list):
            try:
                obj = obj[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(obj, dict):
            obj = obj.get(part)
        else:
            return None
    return obj


def _fill(template, question, history):
    if isinstance(template, str):
        if template == "{history}":
            return history
        if template == "{question}":
            return question
        return template.replace("{question}", question)
    if isinstance(template, dict):
        return {k: _fill(v, question, history) for k, v in template.items()}
    if isinstance(template, list):
        return [_fill(v, question, history) for v in template]
    return template


def call_once(cfg: dict, question: str) -> dict:
    """Sends one question; returns status, latency, the raw reply and the mapped fields."""
    body = _fill(cfg.get("request") or DEFAULT_REQUEST, question, [])
    method = (cfg.get("method") or "POST").upper()
    started = time.perf_counter()
    try:
        r = requests.request(method, cfg["url"], headers=cfg.get("headers") or {}, timeout=min(cfg.get("timeout") or 120, 120),
                             **({"json": body} if method != "GET" else {"params": body}))
    except requests.RequestException as e:
        return {"ok": False, "error": f"Could not reach the chatbot: {e}", "sent": body}
    latency = round(time.perf_counter() - started, 2)
    try:
        data = r.json()
    except ValueError:
        return {"ok": False, "status": r.status_code, "latency_s": latency, "sent": body,
                "error": "The reply is not JSON", "raw": r.text[:2000]}
    mapped = {k: _dig(data, p) for k, p in (cfg.get("response") or DEFAULT_RESPONSE).items()}
    ctx = mapped.get("contexts")
    if cfg.get("contexts_text_key") and isinstance(ctx, list):
        mapped["contexts"] = [c.get(cfg["contexts_text_key"], "") if isinstance(c, dict) else c for c in ctx]
    ok = r.status_code < 400 and isinstance(mapped.get("answer"), str) and bool(mapped["answer"].strip())
    error = None
    if r.status_code >= 400:
        error = f"The chatbot answered HTTP {r.status_code}"
    elif not ok:
        error = "Reached the chatbot, but found no answer text at the 'answer' path. Check the response mapping."
    raw = json.dumps(data, ensure_ascii=False)
    return {"ok": ok, "status": r.status_code, "latency_s": latency, "sent": body, "mapped": mapped,
            "raw": raw[:4000], "error": error}


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]
    return s if len(s) >= 2 else f"bot-{s or 'x'}"


def _mask(v: str) -> str:
    return v if len(v) <= 8 else f"{v[:4]}…{v[-2:]}"


def to_config(b: Chatbot) -> dict:
    """The config.yaml block for one registered chatbot."""
    cfg = {"type": "http", "display_name": b.name, "url": b.url, "method": b.method or "POST",
           "request": json.loads(b.request_template) if b.request_template else DEFAULT_REQUEST,
           "response": json.loads(b.response_map) if b.response_map else DEFAULT_RESPONSE,
           "timeout": b.timeout or 120}
    headers = json.loads(b.headers) if b.headers else {}
    if headers:
        cfg["headers"] = headers
    if b.contexts_text_key:
        cfg["contexts_text_key"] = b.contexts_text_key
    return cfg


def registered_configs(db: Session) -> dict:
    return {b.bot_id: to_config(b) for b in db.query(Chatbot).order_by(Chatbot.id.asc()).all()}


def _dict(b: Chatbot) -> dict:
    headers = json.loads(b.headers) if b.headers else {}
    return {"id": b.id, "bot_id": b.bot_id, "name": b.name, "url": b.url, "method": b.method,
            "headers": {k: _mask(v) for k, v in headers.items()},     # never send keys back in full
            "header_names": list(headers),
            "request_template": json.loads(b.request_template) if b.request_template else None,
            "response_map": json.loads(b.response_map) if b.response_map else None,
            "contexts_text_key": b.contexts_text_key, "timeout": b.timeout,
            "created_at": b.created_at.isoformat() if b.created_at else None}


def _config_bot_ids() -> set[str]:
    from .evaluate_jobs import config_bots   # late import: evaluate_jobs imports this module
    try:
        return set(config_bots())
    except HTTPException:
        return set()


def _cfg_from_body(body: ChatbotIn) -> dict:
    if not re.match(r"^https?://", body.url.strip()):
        raise HTTPException(status_code=400, detail="The URL must start with http:// or https://")
    if body.method.upper() not in ("POST", "GET"):
        raise HTTPException(status_code=400, detail="Method must be POST or GET")
    if body.response_map is not None and not (body.response_map.get("answer") or "").strip():
        raise HTTPException(status_code=400, detail="The response mapping needs an 'answer' path")
    return {"url": body.url.strip(), "method": body.method.upper(), "headers": {k.strip(): v for k, v in body.headers.items() if k.strip()},
            "request": body.request_template or DEFAULT_REQUEST, "response": body.response_map or DEFAULT_RESPONSE,
            "contexts_text_key": (body.contexts_text_key or "").strip() or None, "timeout": body.timeout}


def _apply(b: Chatbot, body: ChatbotIn, keep_headers: Optional[dict] = None):
    cfg = _cfg_from_body(body)
    headers = cfg["headers"]
    if keep_headers:   # a masked value sent back unchanged keeps the stored key
        headers = {k: (keep_headers[k] if k in keep_headers and v == _mask(keep_headers[k]) else v) for k, v in headers.items()}
    b.name, b.url, b.method, b.timeout = body.name.strip(), cfg["url"], cfg["method"], cfg["timeout"]
    b.headers = json.dumps(headers) if headers else None
    b.request_template = json.dumps(body.request_template) if body.request_template else None
    b.response_map = json.dumps(body.response_map) if body.response_map else None
    b.contexts_text_key = cfg["contexts_text_key"]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/chatbots")
def list_chatbots(db: Session = Depends(get_db)):
    return [_dict(b) for b in db.query(Chatbot).order_by(Chatbot.id.asc()).all()]


@router.post("/chatbots")
def create_chatbot(body: ChatbotIn, db: Session = Depends(get_db)):
    bot_id = (body.bot_id or "").strip().lower() or _slug(body.name)
    if not SLUG_RE.match(bot_id):
        raise HTTPException(status_code=400, detail="Chatbot ID: 2-41 characters, lowercase letters, digits, - and _")
    if bot_id in _config_bot_ids() or db.query(Chatbot).filter(Chatbot.bot_id == bot_id).first():
        raise HTTPException(status_code=409, detail=f"A chatbot with ID '{bot_id}' already exists. Pick another ID.")
    b = Chatbot(bot_id=bot_id)
    _apply(b, body)
    db.add(b)
    db.commit()
    db.refresh(b)
    return _dict(b)


@router.put("/chatbots/{chatbot_id}")
def update_chatbot(chatbot_id: int, body: ChatbotIn, db: Session = Depends(get_db)):
    b = db.query(Chatbot).filter(Chatbot.id == chatbot_id).first()
    if not b:
        raise HTTPException(status_code=404, detail="Chatbot not found")
    _apply(b, body, keep_headers=json.loads(b.headers) if b.headers else {})
    db.commit()
    return _dict(b)


@router.delete("/chatbots/{chatbot_id}")
def delete_chatbot(chatbot_id: int, db: Session = Depends(get_db)):
    """Removes the chatbot. Its past runs stay on the Offline evaluation page."""
    b = db.query(Chatbot).filter(Chatbot.id == chatbot_id).first()
    if not b:
        raise HTTPException(status_code=404, detail="Chatbot not found")
    db.delete(b)
    db.commit()
    return {"deleted": chatbot_id}


@router.post("/chatbots/test")
def test_chatbot(body: TestIn):
    """Test settings before saving: sends one question and shows what came back."""
    return call_once(_cfg_from_body(body), body.question)


@router.post("/chatbots/{chatbot_id}/test")
def test_saved_chatbot(chatbot_id: int, question: Optional[str] = None, db: Session = Depends(get_db)):
    b = db.query(Chatbot).filter(Chatbot.id == chatbot_id).first()
    if not b:
        raise HTTPException(status_code=404, detail="Chatbot not found")
    return call_once(to_config(b), question or "What is this document about?")
