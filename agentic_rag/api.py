from contextlib import asynccontextmanager
import json
import mimetypes
import os
from pathlib import Path
import queue
import threading
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import load_config
from src.database import (
    add_message,
    authenticate_user,
    create_conversation,
    create_session,
    create_user,
    delete_conversation,
    delete_session,
    get_conversation,
    get_conversation_history,
    get_user_by_session,
    init_db,
    list_conversations,
    update_message_feedback,
)
from src.doc_preview import prepare_source_preview, resolve_source_path
from src.feedback import list_feedback, record_answer, save_feedback
from src.generator import cancel_generation, load_gguf_model
from src.pipeline import answer_question, answer_question_stream
from src.qa_dataset import generate_qa_dataset
from src.retriever import encode_passages, load_passages

mimetypes.add_type("application/javascript", ".jsx")

SESSION_COOKIE_NAME = "ai_pedia_session"


def warmup_models() -> None:
    """Warm retrieval caches and GGUF weights in background without blocking startup."""
    try:
        config = load_config()
        init_db(config["database_path"])
        cache_dir = str(config["cache_dir"])
        passages = load_passages(
            str(config["knowledge_base_path"]),
            chunk_size=int(config.get("chunk_size") or config.get("chunk_size_words", 1000)),
            chunk_overlap=int(config.get("chunk_overlap", 200)),
            cache_dir=cache_dir,
        )
        encode_passages(tuple(passages), config["embedding_model"], cache_dir=cache_dir)
        if config.get("use_reranker", True) and config.get("rerank_model"):
            from src.retriever import load_reranker_model

            load_reranker_model(config["rerank_model"])
        load_gguf_model(
            config["model"],
            config["model_file"],
            config.get("model_revision", "main"),
            int(config.get("context_length", 4096)),
            int(config.get("n_gpu_layers", 0)),
        )
    except Exception:
        # Warmup is best-effort; requests report exact errors if configuration is invalid.
        pass


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    try:
        config = load_config()
        init_db(config["database_path"])
    except Exception:
        pass
    if os.getenv("AI_PEDIA_SKIP_WARMUP", "0") != "1":
        threading.Thread(target=warmup_models, daemon=True).start()
    yield


app = FastAPI(
    title="AI-Pedia",
    description="Ask questions about AI concepts and papers.",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)

    class Config:
        extra = "forbid"


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=4000,
        description="Question about AI concepts and papers",
    )
    history: list[ConversationMessage] = Field(default_factory=list)
    request_id: str | None = Field(default=None, max_length=128)
    conversation_id: str | None = Field(default=None, max_length=128)

    class Config:
        extra = "forbid"


class StopRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)

    class Config:
        extra = "forbid"


class FeedbackRequest(BaseModel):
    message_id: str = Field(min_length=1, max_length=128)
    feedback: Literal["like", "dislike"] | None = Field(
        default=None,
        description="User rating: 'like' (thumbs up), 'dislike' (thumbs down), or null to clear",
    )
    question: str | None = Field(default=None, max_length=4000)
    answer: str | None = Field(default=None, max_length=16000)

    class Config:
        extra = "forbid"


class SignUpRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6, max_length=256)

    class Config:
        extra = "forbid"


class SignInRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)

    class Config:
        extra = "forbid"


class CreateConversationRequest(BaseModel):
    title: str = Field(default="New conversation", max_length=120)

    class Config:
        extra = "forbid"


def extract_session_token(http_request: Request | None) -> str | None:
    if http_request is None:
        return None
    auth_header = http_request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    cookie_token = http_request.cookies.get(SESSION_COOKIE_NAME)
    return cookie_token.strip() if cookie_token else None


def get_optional_user(http_request: Request | None, config: dict) -> dict | None:
    token = extract_session_token(http_request)
    if not token or "database_path" not in config:
        return None
    return get_user_by_session(config["database_path"], token)


def require_user(http_request: Request, config: dict) -> dict:
    user = get_optional_user(http_request, config)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return user


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=30 * 24 * 60 * 60,
        path="/",
    )


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "app": "AI-Pedia",
        "retrieval": "hybrid (BM25 + sentence-transformer vectors)",
        "default_mode": "hybrid",
    }


@app.get("/client-config")
def client_config():
    config = load_config()
    return {"api_base_url": config.get("api_base_url", "")}


@app.post("/auth/signup")
def signup(payload: SignUpRequest, response: Response):
    try:
        config = load_config()
        user = create_user(
            config["database_path"],
            name=payload.name,
            email=payload.email,
            password=payload.password,
        )
        token = create_session(config["database_path"], user["id"])
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"user": user, "token": token}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Internal Server Error ({type(error).__name__}): {error}",
        ) from error


@app.post("/auth/signin")
def signin(payload: SignInRequest, response: Response):
    try:
        config = load_config()
        user = authenticate_user(
            config["database_path"],
            email=payload.email,
            password=payload.password,
        )
        token = create_session(config["database_path"], user["id"])
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"user": user, "token": token}
    except ValueError as error:
        raise HTTPException(status_code=401, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Internal Server Error ({type(error).__name__}): {error}",
        ) from error


@app.post("/auth/signout")
def signout(http_request: Request, response: Response):
    try:
        config = load_config()
        token = extract_session_token(http_request)
        delete_session(config["database_path"], token)
    except Exception:
        pass
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"status": "signed_out"}


@app.get("/auth/me")
def current_user(http_request: Request):
    config = load_config()
    user = require_user(http_request, config)
    return {"user": user}


@app.get("/conversations")
def get_conversations(http_request: Request):
    config = load_config()
    user = require_user(http_request, config)
    return {"conversations": list_conversations(config["database_path"], user["id"])}


@app.post("/conversations")
def new_conversation(payload: CreateConversationRequest, http_request: Request):
    config = load_config()
    user = require_user(http_request, config)
    conv = create_conversation(config["database_path"], user["id"], title=payload.title)
    return {"conversation": conv}


@app.get("/conversations/{conversation_id}")
def read_conversation(conversation_id: str, http_request: Request):
    config = load_config()
    user = require_user(http_request, config)
    conv = get_conversation(config["database_path"], user["id"], conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conv


@app.delete("/conversations/{conversation_id}")
def remove_conversation(conversation_id: str, http_request: Request):
    config = load_config()
    user = require_user(http_request, config)
    deleted = delete_conversation(config["database_path"], user["id"], conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "deleted", "id": conversation_id}


def resolve_chat_history(config: dict, user: dict | None, request: AskRequest) -> list[dict]:
    """Maintain chat memory from SQLite when signed in, falling back to client history."""
    client_history = [message.model_dump() for message in request.history[-20:]]
    if user and request.conversation_id and "database_path" in config:
        db_history = get_conversation_history(
            config["database_path"],
            user["id"],
            request.conversation_id,
            max_turns=10,
        )
        if db_history:
            return db_history
    return client_history


def persist_turn(config: dict, user: dict | None, request: AskRequest, result: dict) -> dict:
    if user and "database_path" in config:
        stored = add_message(
            config["database_path"],
            user_id=user["id"],
            conversation_id=request.conversation_id,
            message_id=result["message_id"],
            question=result["question"],
            answer=result["answer"],
            sources=result["sources"],
            retrieval_mode=result["retrieval_mode"],
            stopped=bool(result.get("stopped")),
        )
        result["conversation_id"] = stored["conversation_id"]

    if not result.get("stopped"):
        record_answer(
            config["feedback_storage_path"],
            message_id=result["message_id"],
            question=result["question"],
            answer=result["answer"],
            retrieval_mode=result["retrieval_mode"],
            sources=result["sources"],
        )
    return result


@app.post("/ask")
def ask(request: AskRequest, http_request: Request = None):
    try:
        config = load_config()
        user = get_optional_user(http_request, config)
        history = resolve_chat_history(config, user, request)
        result = answer_question(
            request.question,
            config,
            history=history,
            request_id=request.request_id,
        )
        return persist_turn(config, user, request, result)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=f"File not found: {error}") from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=f"Model error: {error}") from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Internal Server Error ({type(error).__name__}): {error}",
        ) from error


def stream_events_sse(
    request: AskRequest,
    config: dict,
    user: dict | None,
    history: list[dict],
    keepalive_seconds: float = 5.0,
):
    """Yield SSE frames and periodic keepalive comments while worker runs."""
    out_queue: queue.Queue[str | None] = queue.Queue()

    def stream_worker():
        try:
            for event in answer_question_stream(
                request.question,
                config,
                history=history,
                request_id=request.request_id,
            ):
                if event["type"] == "done":
                    persisted = persist_turn(config, user, request, dict(event))
                    event["conversation_id"] = persisted.get("conversation_id")
                out_queue.put(f"data: {json.dumps(event, ensure_ascii=False)}\n\n")
        except ValueError as error:
            out_queue.put(f"data: {json.dumps({'type': 'error', 'detail': str(error)})}\n\n")
        except FileNotFoundError as error:
            out_queue.put(f"data: {json.dumps({'type': 'error', 'detail': f'File not found: {error}'})}\n\n")
        except RuntimeError as error:
            out_queue.put(f"data: {json.dumps({'type': 'error', 'detail': f'Model error: {error}'})}\n\n")
        except Exception as error:
            err = f"Internal Server Error ({type(error).__name__}): {error}"
            out_queue.put(f"data: {json.dumps({'type': 'error', 'detail': err})}\n\n")
        finally:
            out_queue.put(None)

    threading.Thread(target=stream_worker, daemon=True).start()
    while True:
        try:
            chunk = out_queue.get(timeout=keepalive_seconds)
        except queue.Empty:
            yield ": keepalive\n\n"
            continue
        if chunk is None:
            break
        yield chunk


@app.post("/ask/stream")
def ask_stream(request: AskRequest, http_request: Request):
    config = load_config()
    user = get_optional_user(http_request, config)
    history = resolve_chat_history(config, user, request)
    return StreamingResponse(
        stream_events_sse(request, config, user, history),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/stop")
def stop(request: StopRequest):
    stopped = cancel_generation(request.request_id)
    return {"status": "stopping" if stopped else "not_found", "request_id": request.request_id}


@app.post("/feedback")
def submit_feedback(request: FeedbackRequest, http_request: Request = None):
    try:
        config = load_config()
        user = get_optional_user(http_request, config)
        record = save_feedback(
            config["feedback_storage_path"],
            message_id=request.message_id,
            feedback=request.feedback,
            question=request.question,
            answer=request.answer,
        )
        if "database_path" in config:
            update_message_feedback(
                config["database_path"],
                message_id=request.message_id,
                feedback=request.feedback,
                user_id=user["id"] if user else None,
            )
        return {"status": "saved", "record": record}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Internal Server Error ({type(error).__name__}): {error}",
        ) from error


@app.get("/feedback")
def get_feedback():
    try:
        config = load_config()
        return list_feedback(config["feedback_storage_path"])
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Internal Server Error ({type(error).__name__}): {error}",
        ) from error


@app.get("/sources/view")
def view_source(file: str = Query(..., min_length=1, max_length=500)):
    """Open a cited source inline (converting .docx/.pptx to PDF only when clicked by user)."""
    try:
        config = load_config()
        kind, content = prepare_source_preview(
            config["knowledge_base_path"],
            file,
            config["cache_dir"],
        )
        if kind == "pdf":
            pdf_path = Path(content)
            safe_name = Path(file).stem + ".pdf"
            return FileResponse(
                pdf_path,
                media_type="application/pdf",
                headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
            )
        if kind == "html":
            return HTMLResponse(content=str(content))
        raw_path = Path(content)
        return FileResponse(
            raw_path,
            headers={"Content-Disposition": f'inline; filename="{raw_path.name}"'},
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not open source ({type(error).__name__}): {error}",
        ) from error


@app.get("/sources/download")
def download_source(file: str = Query(..., min_length=1, max_length=500)):
    try:
        config = load_config()
        target = resolve_source_path(config["knowledge_base_path"], file)
        return FileResponse(target, filename=target.name)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/qa-dataset")
def get_qa_dataset():
    """Return the filtered stratified/random QA dataset JSON (generating if missing)."""
    try:
        config = load_config()
        qa_path = Path(config["qa_dataset_path"])
        if not qa_path.is_file():
            return generate_qa_dataset(
                knowledge_base_path=config["knowledge_base_path"],
                output_path=qa_path,
                total_count=100,
                chunk_size_words=config["chunk_size_words"],
                cache_dir=str(config["cache_dir"]),
            )
        return json.loads(qa_path.read_text(encoding="utf-8"))
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load QA dataset ({type(error).__name__}): {error}",
        ) from error


ui_dir = Path(__file__).resolve().parent / "ui"


@app.middleware("http")
async def disable_ui_browser_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in {"/", "/index.html", "/App.jsx", "/styles.css"}:
        response.headers["Cache-Control"] = "no-store"
    return response


app.mount("/", StaticFiles(directory=ui_dir, html=True), name="frontend")
