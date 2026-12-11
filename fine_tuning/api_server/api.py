"""Project A API: system 1 (base SLM) and system 2 (fine-tuned SLM), common format (guide section 3.5).

    POST /base/ask         system 1  (Phi-4-mini, no adapter)
    POST /finetuned/ask    system 2  (Phi-4-mini + LoRA adapter)
    POST /ask              default system = the fine-tuned model (system 2); this is the address for the evaluation framework
    POST /feedback         thumbs up / down for one answer, stored in data/feedback/feedback.db (see FEEDBACK.md)
    GET  /feedback/stats   counts + thumbs-up rate         (needs the admin token)
    GET  /feedback/export  all rows as CSV or JSONL        (needs the admin token)
    GET  /                 the chatbot page (api_server/static/index.html, a React page served by this same app)
    GET  /docs             Swagger UI
    GET  /health           {"status": "ok", "systems": [...]}   (also /base/health, /finetuned/health)

Request : {"question": "...", "history": [{"role": "user|assistant", "content": "..."}]}
Response: {"answer", "contexts": [], "route": null, "latency_s", "tokens": {"input", "output"}, "trace": []}

Environment: SERVE (both | base | finetuned | mock, default both; use finetuned on a 4 GB GPU, mock = no model for UI work),
             ADAPTER_PATH (folder with adapter_config.json),
             EXPECT_RUN (optional: refuse to start unless the adapter is this run, e.g. ft_r16_e6_final_v1),
             SLM_CONFIG (optional path to slm_config.yaml),
             GUARD (0 = switch the guardrails off), SCOPE_GATE (0 = switch the off-topic gate off), TOPIC_ROUTER (0 = switch the LLM topic router off), SMALL_TALK (0 = switch the small-talk gate off), SMALL_TALK_BACKEND (auto | ngram | embed),
             FEEDBACK_DB (path of the feedback database, default data/feedback/feedback.db),
             FEEDBACK_ADMIN_TOKEN (secret that unlocks /feedback/stats and /feedback/export; unset = those two are disabled).
Small talk (hi, thanks, who are you ...) is answered by similarity ranking against data/small_talk.json BEFORE the
model is called; those replies have route "small_talk" and 0 tokens.
Run from fine_tuning/:   uvicorn api_server.api:app --host 0.0.0.0 --port 8000
"""
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # fine_tuning/  -> `src`
sys.path.insert(0, str(HERE.parents[1]))      # repo root     -> `common`

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.encoders import jsonable_encoder  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from common.interface import AskRequest, AskResponse  # noqa: E402
from src.serving import Registry, SystemNotLoaded, load_registry  # noqa: E402
from src.small_talk import SmallTalk, load_settings as load_small_talk_settings  # noqa: E402
from src.scope_gate import ScopeGate, load_settings as load_scope_settings  # noqa: E402
from src.topic_router import TopicRouter, load_settings as load_router_settings  # noqa: E402
from src.guard import Guard, load_settings as load_guard_settings  # noqa: E402
from src.accounts import Accounts, AccountError  # noqa: E402
from src.feedback_store import FeedbackIn, FeedbackStore, check_admin, rows_to_csv, rows_to_jsonl  # noqa: E402

state = {"registry": Registry(), "feedback": None, "accounts": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    guard_cfg = load_guard_settings()                                                   # GUARD=0 switches the guardrails off
    st_cfg = load_small_talk_settings()
    scope_cfg = load_scope_settings()                                                   # SCOPE_GATE=0 switches the topic gate off
    router_cfg = load_router_settings()                                                 # TOPIC_ROUTER=0 switches the LLM topic router off
    router = TopicRouter(router_cfg) if router_cfg.get("enabled") else None
    gate = SmallTalk(st_cfg) if st_cfg.get("enabled") else None                        # SMALL_TALK=0 switches it off
    state["registry"] = load_registry(os.getenv("SERVE", "both"), os.getenv("SLM_CONFIG") or None,
                                      os.getenv("ADAPTER_PATH") or None,
                                      expect_run=os.getenv("EXPECT_RUN") or None,
                                      small_talk=gate,
                                      router=router,
                                      scope=ScopeGate(scope_cfg) if scope_cfg.get("enabled") else None,
                                      guard=Guard(guard_cfg) if guard_cfg.get("enabled") else None)   # models are loaded ONCE at startup
    state["registry"].info["small_talk"] = (
        {"enabled": True, "backend": gate.index.name, "threshold": gate.threshold, "intents": len(gate.intents)}
        if gate else {"enabled": False})
    state["registry"].info["guardrails"] = {"enabled": bool(guard_cfg.get("enabled"))}
    state["registry"].info["topic_router"] = {"enabled": bool(router and router.enabled)}
    state["registry"].info["scope_gate"] = {"enabled": bool(scope_cfg.get("enabled")), "threshold": scope_cfg.get("threshold")}
    try:
        state["feedback"] = FeedbackStore()                                             # data/feedback/feedback.db
    except Exception as e:                                                              # the chat must still work without it
        logging.getLogger("api").warning("feedback storage unavailable: %s", e)
        state["feedback"] = None
    state["accounts"] = Accounts()                                                      # data/app/app.db (users, sessions, chats)
    yield


app = FastAPI(title="Project A - base and fine-tuned SLM", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])   # the React page


@app.exception_handler(RequestValidationError)
async def bad_request(_: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"detail": jsonable_encoder(exc.errors())})


def _ask(name: str, req: AskRequest) -> dict:
    try:
        return state["registry"].ask(name, req.question, [h.model_dump() for h in req.history])
    except SystemNotLoaded as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok", "systems": state["registry"].names(), "info": state["registry"].info}


@app.get("/{system}/health")
def system_health(system: str):
    if system not in state["registry"].names():
        raise HTTPException(status_code=503, detail=f"system '{system}' is not loaded")
    return {"status": "ok", "system": system}


@app.post("/base/ask", response_model=AskResponse)
def ask_base(req: AskRequest):
    return _ask("base", req)


@app.post("/finetuned/ask", response_model=AskResponse)
def ask_finetuned(req: AskRequest):
    return _ask("finetuned", req)


@app.post("/ask", response_model=AskResponse)
def ask_default(req: AskRequest):
    name = state["registry"].default()
    if name is None:
        raise HTTPException(status_code=503, detail="no system loaded")
    return _ask(name, req)


# ------------------------------------------------------------------ feedback (thumbs up / down)
def _store() -> FeedbackStore:
    if state.get("feedback") is None:
        raise HTTPException(status_code=503, detail="feedback storage is not available")
    return state["feedback"]


def _require_admin(request: Request) -> None:
    if not os.getenv("FEEDBACK_ADMIN_TOKEN"):
        raise HTTPException(status_code=403, detail="disabled: set FEEDBACK_ADMIN_TOKEN, or run scripts/export_feedback.py on the laptop")
    if not check_admin(request.headers.get("x-admin-token") or request.query_params.get("token")):
        raise HTTPException(status_code=401, detail="missing or wrong admin token (header X-Admin-Token)")


@app.post("/feedback")
def post_feedback(fb: FeedbackIn):
    reg = state["registry"]
    system = reg.default()
    run = ((reg.info.get(system) or {}).get("run_name")) if system else None
    return _store().record(fb, system, run)


@app.get("/feedback/stats")
def feedback_stats(request: Request, source: str = None):
    _require_admin(request)
    return _store().stats(source)


@app.get("/feedback/export")
def feedback_export(request: Request, format: str = "csv", since: str = None, source: str = None, rating: int = None):
    _require_admin(request)
    rows = _store().export_rows(since=since, source=source, rating=rating)
    if format == "jsonl":
        return Response(rows_to_jsonl(rows), media_type="application/x-ndjson",
                        headers={"Content-Disposition": 'attachment; filename="feedback.jsonl"'})
    if format != "csv":
        raise HTTPException(status_code=400, detail="format must be csv or jsonl")
    return Response(rows_to_csv(rows), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="feedback.csv"'})


# ------------------------------------------------------------------ accounts, chat sessions, saved chats
COOKIE = "auth"


class SignupIn(BaseModel):
    name: str = Field(max_length=100)
    email: str = Field(max_length=200)
    password: str = Field(max_length=300)


class LoginIn(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=300)


class SessionAskIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class RenameIn(BaseModel):
    title: str = Field(max_length=200)


@app.exception_handler(AccountError)
async def account_error(_: Request, exc: AccountError):
    return JSONResponse(status_code=exc.status, content={"detail": str(exc)})


def _set_cookie(request: Request, response: Response, token: str) -> None:
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"     # the tunnel is https, localhost is http
    response.set_cookie(COOKIE, token, max_age=30 * 24 * 3600, httponly=True, samesite="lax", secure=secure, path="/")


def _user(request: Request) -> dict:
    user = state["accounts"].user_for_token(request.cookies.get(COOKIE))
    if user is None:
        raise HTTPException(status_code=401, detail="Please log in.")
    return user


@app.post("/auth/signup")
def auth_signup(body: SignupIn, request: Request, response: Response):
    user, token = state["accounts"].signup(body.name, body.email, body.password)
    _set_cookie(request, response, token)
    return {"user": user}


@app.post("/auth/login")
def auth_login(body: LoginIn, request: Request, response: Response):
    user, token = state["accounts"].login(body.email, body.password)
    _set_cookie(request, response, token)
    return {"user": user}


@app.post("/auth/logout")
def auth_logout(request: Request, response: Response):
    state["accounts"].logout(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@app.get("/auth/me")
def auth_me(request: Request):
    return {"user": _user(request)}


@app.get("/sessions")
def sessions_list(request: Request):
    return {"sessions": state["accounts"].list_sessions(_user(request)["id"])}


@app.post("/sessions")
def sessions_create(request: Request):
    return state["accounts"].create_session(_user(request)["id"])


@app.get("/sessions/{sid}/messages")
def sessions_messages(sid: str, request: Request):
    return {"messages": state["accounts"].messages(_user(request)["id"], sid)}


@app.patch("/sessions/{sid}")
def sessions_rename(sid: str, body: RenameIn, request: Request):
    state["accounts"].rename_session(_user(request)["id"], sid, body.title)
    return {"ok": True}


@app.delete("/sessions/{sid}")
def sessions_delete(sid: str, request: Request):
    state["accounts"].delete_session(_user(request)["id"], sid)
    return {"ok": True}


@app.post("/sessions/{sid}/ask")
def sessions_ask(sid: str, body: SessionAskIn, request: Request):
    """One chat turn for a logged-in user: earlier turns come from the database (last 10 exchanges, src/memory.py),
    the answer is stored with the question, and the response is the common format plus the saved message ids."""
    acc, uid = state["accounts"], _user(request)["id"]
    history = acc.history(uid, sid)                                     # also checks that the chat is this user's
    name = state["registry"].default()
    if name is None:
        raise HTTPException(status_code=503, detail="no system loaded")
    res = _ask(name, AskRequest(question=body.question, history=history))
    saved = acc.add_exchange(uid, sid, body.question, res.get("answer", ""), res.get("route"), res.get("latency_s"))
    return {**res, **saved}


# the chatbot page: served by the same app, so ONE service gives UI + API (must be registered LAST)
STATIC = HERE / "static"
if (STATIC / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="ui")
