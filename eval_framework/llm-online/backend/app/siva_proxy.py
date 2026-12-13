"""Pass-through proxy for Siva's chatbot, so real user traffic is monitored.

Siva's frontend only changes its API base URL from his backend to  <this backend>/siva .
Every call (/auth/signin, /ask, /ask/stream, /feedback, ...) is forwarded to his backend
unchanged, headers (including Authorization: Bearer) and all, and his reply comes back unchanged.
On the way, this module also:
  - logs every /ask and /ask/stream question + answer + sources into request_logs (chatbot "sivaselvan"),
    with the LLM-judge quality scores, like Henry's traffic;
  - records every /feedback like/dislike against the matching logged answer.

His backend address comes from SIVASELVAN_ENDPOINT in .env (the /ask URL; /ask is removed to get the base).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Optional

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import Response, StreamingResponse

router = APIRouter(tags=["siva proxy"])

CHATBOT = "sivaselvan"
ROUTES = {"hybrid": "retrieve", "smalltalk": "small_talk", "irrelevant": "direct_answer"}
# hop-by-hop / recomputed headers that must not be copied across
SKIP_HEADERS = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "accept-encoding",
                "content-encoding", "upgrade", "te", "trailer", "proxy-authorization", "proxy-authenticate"}


def siva_base() -> Optional[str]:
    url = (os.getenv("SIVASELVAN_ENDPOINT") or "").strip().rstrip("/")
    if not url:
        return None
    for tail in ("/ask/stream", "/ask"):
        if url.endswith(tail):
            return url[: -len(tail)]
    return url


def _fwd_headers(request: Request) -> dict:
    return {k: v for k, v in request.headers.items() if k.lower() not in SKIP_HEADERS}


def _back_headers(resp: httpx.Response) -> dict:
    # CORS headers come from this backend's own CORS middleware; copying Siva's as well would duplicate them
    return {k: v for k, v in resp.headers.items()
            if k.lower() not in SKIP_HEADERS and not k.lower().startswith("access-control-")}


def _usage(data) -> dict:
    """Read token counts from Siva's reply, whatever names he used. Returns {"input": n, "output": n}."""
    if not isinstance(data, dict):
        return {}
    u = data.get("usage") or data.get("tokens") or data.get("token_usage") or {}
    if not isinstance(u, dict):
        return {}
    def first(*keys):
        for k in keys:
            v = u.get(k)
            if isinstance(v, (int, float)):
                return int(v)
        return None
    inp = first("prompt_tokens", "input_tokens", "input", "prompt")
    out = first("completion_tokens", "output_tokens", "output", "completion")
    total = first("total_tokens", "total")
    if out is None and total is not None and inp is not None:
        out = max(total - inp, 0)
    if inp is None and out is None and total is not None:
        out = total
    return {k: v for k, v in (("input", inp), ("output", out)) if v is not None}


def _contexts(sources) -> list:
    return [s.get("text", "") if isinstance(s, dict) else str(s) for s in (sources or [])]


async def _log(question: str, history: list, answer: str, sources: list, mode: Optional[str],
               message_id: Optional[str], latency: float, error: Optional[str] = None,
               tokens: Optional[dict] = None):
    """Store one exchange like main.py does for Henry (runs after the reply has been sent)."""
    from . import main as m   # late import: main imports this module
    db = m.SessionLocal()
    try:
        result = {"answer": answer, "contexts": _contexts(sources), "route": ROUTES.get(mode or "", mode),
                  "latency_s": latency, "tokens": tokens or {}, "trace": {"sources": sources, "message_id": message_id,
                                                                  "retrieval_mode": mode}}
        if error:
            log = m.save_interaction(db=db, chatbot_name=CHATBOT, question=question, history=history,
                                     status="failed", error_message=error, end_to_end_latency=latency)
        else:
            scores = await m.safely_evaluate(question, answer, result["contexts"])
            log = m.save_interaction(db=db, chatbot_name=CHATBOT, question=question, history=history,
                                     result=result, end_to_end_latency=latency, quality_scores=scores)
        if message_id and log is not None and not getattr(log, "external_id", None):
            log.external_id = f"{CHATBOT}:{message_id}"   # lets a later like/dislike find this answer
            db.commit()
    except Exception as e:  # noqa: BLE001 - monitoring must never break the user's chat
        db.rollback()
        print("Siva proxy log failed:", repr(e))
    finally:
        db.close()


def _record_vote(body: dict):
    from . import main as m
    from .feedback_import import record_direct_feedback
    db = m.SessionLocal()
    try:
        vote = dict(body)
        vote.setdefault("chatbot_name", CHATBOT)
        if vote.get("message_id"):
            vote.setdefault("id", vote["message_id"])
        record_direct_feedback(db, vote)   # a cleared vote (feedback null) is simply not stored
    except Exception as e:  # noqa: BLE001
        db.rollback()
        print("Siva proxy feedback failed:", repr(e))
    finally:
        db.close()


def _parse_json(raw: bytes) -> dict:
    try:
        data = json.loads(raw or b"{}")
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


@router.api_route("/siva/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def siva_proxy(path: str, request: Request):
    base = siva_base()
    if not base:
        return Response('{"detail":"SIVASELVAN_ENDPOINT is not set on the monitoring backend"}',
                        status_code=503, media_type="application/json")
    url = f"{base}/{path}"
    if request.url.query:
        url += f"?{request.url.query}"
    body = await request.body()
    headers = _fwd_headers(request)
    path_clean = path.strip("/")
    sent = _parse_json(body) if request.method == "POST" else {}

    if path_clean == "ask/stream" and request.method == "POST":
        return await _stream(url, headers, body, sent)

    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.request(request.method, url, headers=headers, content=body)
    except httpx.HTTPError as e:
        if path_clean == "ask":
            asyncio.create_task(_log(sent.get("question", ""), sent.get("history") or [], "", [], None, None,
                                     time.perf_counter() - started, error=str(e)))
        return Response('{"detail":"Could not reach Siva\'s chatbot"}', status_code=502, media_type="application/json")
    latency = time.perf_counter() - started

    if path_clean == "ask" and request.method == "POST":
        if resp.status_code < 400:
            data = _parse_json(resp.content)
            asyncio.create_task(_log(sent.get("question", ""), sent.get("history") or [], data.get("answer", ""),
                                     data.get("sources") or [], data.get("retrieval_mode"), data.get("message_id"), latency,
                                     tokens=_usage(data)))
        else:
            asyncio.create_task(_log(sent.get("question", ""), sent.get("history") or [], "", [], None, None, latency,
                                     error=f"HTTP {resp.status_code}"))
    elif path_clean == "feedback" and request.method == "POST" and resp.status_code < 400 and sent:
        await asyncio.to_thread(_record_vote, sent)

    return Response(resp.content, status_code=resp.status_code, headers=_back_headers(resp))


async def _stream(url: str, headers: dict, body: bytes, sent: dict):
    """Forward the Server-Sent Events as they arrive; collect the answer to log it at the end."""
    client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0))
    started = time.perf_counter()
    try:
        req = client.build_request("POST", url, headers=headers, content=body)
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as e:
        await client.aclose()
        asyncio.create_task(_log(sent.get("question", ""), sent.get("history") or [], "", [], None, None,
                                 time.perf_counter() - started, error=str(e)))
        return Response('{"detail":"Could not reach Siva\'s chatbot"}', status_code=502, media_type="application/json")

    state = {"tokens": [], "answer": None, "sources": [], "mode": None, "message_id": None, "error": None, "usage": {}}

    def read_event(line: str):
        if not line.startswith("data:"):
            return
        try:
            ev = json.loads(line[5:].strip())
        except ValueError:
            return
        if not isinstance(ev, dict):
            return
        kind = ev.get("type")
        if kind == "token":
            piece = ev.get("token", ev.get("content", ev.get("text", ev.get("delta", ""))))
            if isinstance(piece, str):
                state["tokens"].append(piece)
        elif kind == "sources":
            state["sources"] = ev.get("sources") or ev.get("data") or []
        elif kind == "error":
            state["error"] = str(ev.get("message") or ev.get("detail") or ev.get("error") or "stream error")
        for key in ("retrieval_mode", "message_id", "answer"):   # 'done' (or any event) may carry these
            if ev.get(key):
                state["mode" if key == "retrieval_mode" else key] = ev[key]
        if _usage(ev):   # usually on the 'done' event
            state["usage"] = _usage(ev)
        if kind == "sources" and ev.get("retrieval_mode"):
            state["mode"] = ev["retrieval_mode"]

    async def relay():
        buffer = ""
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
                buffer += chunk.decode("utf-8", errors="replace")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    read_event(line.strip())
            if buffer.strip():
                read_event(buffer.strip())
        finally:
            await resp.aclose()
            await client.aclose()
            answer = state["answer"] if isinstance(state["answer"], str) else "".join(state["tokens"])
            error = state["error"] or (f"HTTP {resp.status_code}" if resp.status_code >= 400 else None)
            asyncio.create_task(_log(sent.get("question", ""), sent.get("history") or [], answer, state["sources"],
                                     state["mode"], state["message_id"], time.perf_counter() - started, error=error,
                                     tokens=state["usage"]))

    return StreamingResponse(relay(), status_code=resp.status_code, headers=_back_headers(resp),
                             media_type=resp.headers.get("content-type", "text/event-stream"))
