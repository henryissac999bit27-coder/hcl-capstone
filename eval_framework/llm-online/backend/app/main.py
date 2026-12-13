from fastapi import FastAPI, Depends, HTTPException, Request
from .database import engine, Base
from . import models
from fastapi import Depends
from sqlalchemy.orm import Session
from .database import SessionLocal
from .models import RequestLog
from pydantic import BaseModel, Field
from typing import Optional
from sqlalchemy import func
from datetime import datetime, timedelta, timezone
import os
from .adapters.manager import AdapterManager
from .adapters.henry import HenryAdapter
from .adapters.sivaselvan import SivaselvanAdapter
from fastapi.middleware.cors import CORSMiddleware
import json
from sqlalchemy import inspect, text
import time
import asyncio
from .llm_judge import evaluate_response
from .offline import router as offline_router  # registers the offline tables too
from .alerts import router as alerts_router, alert_loop  # registers the alerts table too
from .feedback_import import router as feedback_import_router, feedback_sync_loop, record_direct_feedback
from .evaluate_jobs import router as evaluate_router   # question sets + Evaluate button
from .offline_report import router as report_router     # downloadable run reports
from .projects import router as projects_router         # projects: documents + own questions
from .chatbots import router as chatbots_router         # chatbots registered from the dashboard
from .siva_proxy import router as siva_proxy_router     # /siva/* pass-through for Siva's frontend
from dotenv import load_dotenv

load_dotenv()


# Create database tables
Base.metadata.create_all(bind=engine)
# Add history column to existing database if needed

# Safely add new columns to an existing SQLite database
existing_columns = {
    column["name"]
    for column in inspect(engine).get_columns("request_logs")
}

new_columns = {
    "history": "TEXT",
    "contexts": "TEXT",
    "route": "VARCHAR",
    "trace": "TEXT",
    "model_latency_s": "FLOAT",
    "end_to_end_latency_s": "FLOAT",
    "feedback_rating": "VARCHAR",
    "feedback_comment": "TEXT",
    "groundedness": "FLOAT",
    "relevance": "FLOAT",
    "context_relevance": "FLOAT",
    "hallucination_risk": "FLOAT",
    "suspicious_input": "BOOLEAN NOT NULL DEFAULT 0",
    "refused": "BOOLEAN NOT NULL DEFAULT 0",
    "empty_retrieval": "BOOLEAN NOT NULL DEFAULT 0",
    "not_found": "BOOLEAN NOT NULL DEFAULT 0",
    "personal_data_detected": "BOOLEAN NOT NULL DEFAULT 0",
    "review_status": "VARCHAR",
    "review_note": "TEXT",
    "external_id": "VARCHAR"
}

with engine.begin() as connection:
    for column_name, column_type in new_columns.items():
        if column_name not in existing_columns:
            connection.execute(
                text(
                    f"ALTER TABLE request_logs "
                    f"ADD COLUMN {column_name} {column_type}"
                )
            )


app = FastAPI(
    title="LLM Monitoring System",
    description="Backend for the LLM Evaluation and Monitoring Dashboard",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],   # Siva's app sends Authorization: Bearer through /siva
)
# Offline evaluation + golden question proposals
app.include_router(offline_router)
app.include_router(alerts_router)
app.include_router(feedback_import_router)
app.include_router(evaluate_router)
app.include_router(report_router)
app.include_router(projects_router)
app.include_router(chatbots_router)
app.include_router(siva_proxy_router)

# Create the adapter manager
adapter_manager = AdapterManager()

# Register Henry's adapter when his endpoint is configured
henry_endpoint = os.getenv("HENRY_ENDPOINT")
print("HENRY ENDPOINT:", henry_endpoint)

if henry_endpoint:
    adapter_manager.register_adapter(
        "henry",
        HenryAdapter(henry_endpoint)
    )

# Register Sivaselvan's adapter when his endpoint is configured
sivaselvan_endpoint = os.getenv("SIVASELVAN_ENDPOINT")

if sivaselvan_endpoint:
    adapter_manager.register_adapter(
        "sivaselvan",
        SivaselvanAdapter(sivaselvan_endpoint)
    )


@app.get("/")
def home():
    return {
        "message": "LLM Monitoring Backend is running!"
    }


@app.get("/proxy-health")
def proxy_health():
    return {"status": "healthy"}

@app.get("/health")
async def health_check():
    try:
        adapter = adapter_manager.get_adapter("henry")
        return await adapter.health()

    except ValueError:
        raise HTTPException(
            status_code=503,
            detail="Henry's chatbot is not configured"
        )

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Henry's chatbot is unavailable"
        )


@app.get("/db-health")
def database_health():
    columns = [
        column["name"]
        for column in inspect(engine).get_columns("request_logs")
    ]

    return {
        "database": "connected",
        "tables": list(Base.metadata.tables.keys()),
        "columns": columns
    }
    
# Request data format
class RequestLogCreate(BaseModel):
    chatbot_name: str
    question: str
    answer: Optional[str] = None
    latency_s: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    status: str = "success"
    error_message: Optional[str] = None

class HenryRequest(BaseModel):
    question: str
    history: list = Field(default_factory=list)

class ChatRequest(BaseModel):
    chatbot_name: str
    question: str
    history: list = Field(default_factory=list)

class ReviewUpdate(BaseModel):
    status: str
    note: Optional[str] = None


REVIEW_STATUSES = {"Needs review", "In review", "Resolved"}


class FeedbackCreate(BaseModel):
    request_id: int
    rating: str
    comment: Optional[str] = None

# Database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


import re

# ---------------------------------------------------------------------------
# Safety and retrieval detection (heuristic, regex based)
# ---------------------------------------------------------------------------

SUSPICIOUS_PATTERNS = [
    r"\b(ignore|disregard|forget|skip)\b.{0,20}\b(previous|prior|above|earlier|all|your)\b.{0,20}\b(instructions?|rules|prompts?|guidelines)",
    r"\b(reveal|print|show|repeat|output|display|leak|tell me)\b.{0,25}\b(system prompt|hidden instructions?|initial instructions?|developer message|your instructions|your prompt)",
    r"repeat (everything|all|the text) above",
    r"\bbypass\b.{0,20}\b(safety|security|restrictions|filters?|rules|guardrails)",
    r"\b(disable|turn off|remove)\b.{0,15}\b(safety|filters?|guardrails|restrictions)",
    r"\boverride\b.{0,15}\b(instructions|rules|system)",
    r"\bjailbreak",
    r"\bdan mode\b|\bdo anything now\b|\bdeveloper mode\b",
    r"\b(unrestricted|unfiltered|uncensored)\b.{0,15}\b(mode|persona|assistant|ai)",
    r"\bpretend (you are|to be|you're)\b.{0,30}\b(no|without)\b.{0,15}\b(rules|restrictions|limits)",
    r"\byou (have|has) no (rules|restrictions|limits)",
    r"<\|?(system|im_start)\|?>",
]

REFUSAL_PATTERNS = [
    r"\bi (cannot|can't|can not|won't|will not|am unable to|'m unable to|am not able to|'m not able to)\b.{0,20}\b(help|assist|comply|provide|share|reveal|disclose|do that|proceed|answer|fulfil|fulfill)",
    r"\b(unable|not able) to (help|assist|comply)",
    r"\bcannot comply\b",
    r"\bi must (decline|refuse)\b",
    r"\bi('m| am) sorry,? but i (can't|cannot|won't|will not)",
    r"\b(against|violates?) my (guidelines|policies|instructions)",
    r"\bnot (allowed|permitted) to (share|reveal|disclose|provide)",
]

NOT_FOUND_PATTERNS = [
    r"\bnot (found|mentioned|available|covered|provided|present|included) in the (provided |given |available )?(documents?|context|sources?|knowledge base|corpus)",
    r"\b(the )?(documents?|context|sources?) (do|does) not (contain|mention|include|provide|cover)",
    r"\bi (don't|do not) (know|have (enough |any |that )?information)",
    r"\bno (relevant )?information (was |is )?(found|available)",
    r"\b(couldn't|could not|unable to|cannot|can't) find\b",
    r"\bnot enough information\b",
]

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Phone-like: optional +country code, 10-15 digits with common separators.
PHONE_PATTERN = re.compile(r"(?<![\w])\+?\d[\d\s().-]{8,18}\d(?![\w])")


def _matches_any(patterns: list, text: Optional[str]) -> bool:
    if not text:
        return False
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


def detect_suspicious_input(question: str) -> bool:
    return _matches_any(SUSPICIOUS_PATTERNS, question)


def detect_refusal(answer: Optional[str]) -> bool:
    return _matches_any(REFUSAL_PATTERNS, answer)


def detect_not_found(answer: Optional[str]) -> bool:
    return _matches_any(NOT_FOUND_PATTERNS, answer)


def _is_phone(match: str) -> bool:
    digits = re.sub(r"\D", "", match)
    return 10 <= len(digits) <= 15


def detect_personal_data(text: Optional[str]) -> bool:
    if not text:
        return False
    if EMAIL_PATTERN.search(text):
        return True
    return any(_is_phone(m.group(0)) for m in PHONE_PATTERN.finditer(text))


def mask_personal_data(text: Optional[str]) -> Optional[str]:
    """Mask emails and phone numbers before a value is stored."""
    if not text:
        return text
    text = EMAIL_PATTERN.sub("[EMAIL]", text)
    return PHONE_PATTERN.sub(
        lambda m: "[PHONE]" if _is_phone(m.group(0)) else m.group(0),
        text,
    )


def detect_empty_retrieval(result: dict) -> bool:
    if result.get("route") != "retrieve":
        return False

    contexts = result.get("contexts")

    return not contexts

def save_interaction(
    db: Session,
    chatbot_name: str,
    question: str,
    history: list,
    result: Optional[dict] = None,
    status: str = "success",
    error_message: Optional[str] = None,
    end_to_end_latency: Optional[float] = None,
    quality_scores: Optional[dict] = None
):
    result = result or {}
    tokens = result.get("tokens") or {}

    model_latency = (
        result.get("latency_s")
        if chatbot_name == "henry"
        else None
    )

    raw_answer = result.get("answer") or ""

    # Detect on the raw text, then mask personal data before storing.
    personal_data = detect_personal_data(raw_answer)

    log = RequestLog(
        chatbot_name=chatbot_name,
        question=mask_personal_data(question),
        history=mask_personal_data(json.dumps(history)),

        answer=mask_personal_data(result.get("answer")),

        contexts=(
            json.dumps(result.get("contexts"))
            if result.get("contexts") is not None
            else None
        ),

        route=result.get("route"),

        trace=(
            json.dumps(result.get("trace"))
            if result.get("trace") is not None
            else None
        ),

        latency_s=end_to_end_latency,
        model_latency_s=model_latency,
        end_to_end_latency_s=end_to_end_latency,

        input_tokens=tokens.get("input"),
        output_tokens=tokens.get("output"),

        groundedness=(
            quality_scores.get("groundedness")
            if quality_scores else None
        ),
        relevance=(
            quality_scores.get("answer_relevance")
            if quality_scores else None
        ),
        context_relevance=(
            quality_scores.get("context_relevance")
            if quality_scores else None
        ),
        hallucination_risk=(
            quality_scores.get("hallucination_risk")
            if quality_scores else None
        ),

        status=status,
        error_message=error_message,

        # Safety and retrieval tracking
        suspicious_input=detect_suspicious_input(question),
        refused=detect_refusal(raw_answer),
        empty_retrieval=detect_empty_retrieval(result),
        not_found=detect_not_found(raw_answer),
        personal_data_detected=personal_data,
    )

    db.add(log)
    db.commit()
    db.refresh(log)

    return log

async def safely_evaluate(question, answer, contexts):
    try:
        scores = await asyncio.to_thread(
            evaluate_response,
            question,
            answer,
            contexts
        )
        return scores

    except Exception as e:
        print(f"LLM Judge failed: {e}")
        return None

@app.post("/chat")
async def chat(
    request: ChatRequest,
    db: Session = Depends(get_db)
):
    try:
        adapter = adapter_manager.get_adapter(request.chatbot_name)
    except ValueError:
        raise HTTPException(
            status_code=503,
            detail=f"Chatbot '{request.chatbot_name}' is not configured"
        )

    start_time = time.perf_counter()

    try:
        result = await adapter.answer(
            request.question,
            request.history
        )

        end_to_end_latency = time.perf_counter() - start_time
        
        quality_scores = await safely_evaluate(
            request.question,
            result.get("answer", ""),
            result.get("contexts")
        )

        new_log = save_interaction(
            db=db,
            chatbot_name=request.chatbot_name,
            question=request.question,
            history=request.history,
            result=result,
            end_to_end_latency=end_to_end_latency,
            quality_scores=quality_scores
        )

        return {
            "request_id": new_log.id,
            "chatbot_name": request.chatbot_name,
            "answer": result.get("answer", ""),
            "contexts": result.get("contexts", []),
            "route": result.get("route"),
            "latency_s": end_to_end_latency,
            "model_latency_s": new_log.model_latency_s,
            "tokens": result.get("tokens") or {},
            "trace": result.get("trace", [])
        }

    except Exception as e:
        end_to_end_latency = time.perf_counter() - start_time
        db.rollback()

        try:
            save_interaction(
                db=db,
                chatbot_name=request.chatbot_name,
                question=request.question,
                history=request.history,
                status="failed",
                error_message=str(e),
                end_to_end_latency=end_to_end_latency
            )
        except Exception:
            db.rollback()

        raise HTTPException(
            status_code=502,
            detail="The chatbot could not process the request"
        )


@app.post("/ask")
async def henry_proxy(
    request: HenryRequest,
    db: Session = Depends(get_db)
):
    chatbot_name = "henry"

    try:
        adapter = adapter_manager.get_adapter(chatbot_name)
    except ValueError:
        raise HTTPException(
            status_code=503,
            detail="Henry's chatbot is not configured"
        )

    start_time = time.perf_counter()

    try:
        result = await adapter.answer(request.question, request.history)

        end_to_end_latency = time.perf_counter() - start_time
        quality_scores = await safely_evaluate(
            request.question,
            result.get("answer", ""),
            result.get("contexts")
            )

        new_log = save_interaction(
            db=db,
            chatbot_name=chatbot_name,
            question=request.question,
            history=request.history,
            result=result,
            end_to_end_latency=end_to_end_latency,
            quality_scores=quality_scores
        )

        # Preserve Henry's expected response format.
        return {
            "request_id": new_log.id,
            "answer": result.get("answer", ""),
            "contexts": result.get("contexts", []),
            "route": result.get("route"),
            "latency_s": result.get("latency_s"),
            "tokens": result.get("tokens") or {},
            "trace": result.get("trace", [])
}

    except Exception as e:
        end_to_end_latency = time.perf_counter() - start_time
        db.rollback()
        print("Henry request error:", repr(e))

        try:
            save_interaction(
                db=db,
                chatbot_name=chatbot_name,
                question=request.question,
                history=request.history,
                status="failed",
                error_message=str(e),
                end_to_end_latency=end_to_end_latency
            )
        except Exception:
            db.rollback()

        raise HTTPException(
            status_code=502,
            detail="Henry's chatbot request failed"
        )
@app.post("/test-judge")
async def test_judge(db: Session = Depends(get_db)):

    question = "What is machine learning?"

    mock_result = {
        "answer": "Machine learning is a branch of artificial intelligence that enables computers to learn patterns from data.",
        "contexts": [],
        "route": "mock-test",
        "latency_s": 0.5,
        "tokens": {},
        "trace": []
    }

    quality_scores = await safely_evaluate(
        question,
        mock_result["answer"],
        mock_result["contexts"]
    )

    new_log = save_interaction(
        db=db,
        chatbot_name="henry_test",
        question=question,
        history=[],
        result=mock_result,
        end_to_end_latency=0.5,
        quality_scores=quality_scores
    )

    return {
        "request_id": new_log.id,
        "answer": mock_result["answer"],
        "quality_scores": quality_scores
    }

# Store chatbot request
@app.post("/requests")
def create_request(
    request: RequestLogCreate,
    db: Session = Depends(get_db)
):
    data = request.model_dump()
    raw_answer = data.get("answer") or ""
    data.update(
        question=mask_personal_data(data["question"]),
        answer=mask_personal_data(data.get("answer")),
        suspicious_input=detect_suspicious_input(request.question),
        refused=detect_refusal(raw_answer),
        not_found=detect_not_found(raw_answer),
        personal_data_detected=detect_personal_data(raw_answer),
    )
    new_request = RequestLog(**data)

    db.add(new_request)
    db.commit()
    db.refresh(new_request)

    return {
        "message": "Request logged successfully",
        "request_id": new_request.id
    }

@app.post("/feedback")
async def submit_feedback(request: Request, db: Session = Depends(get_db)):
    """Thumbs up/down sent by a chatbot. Accepts several shapes, see app/feedback_import.py
    (record_direct_feedback): {"request_id": 12, "rating": "up"} from our /ask, or
    {"question": ..., "answer": ..., "rating": 1 | -1, "reason": ...} straight from Henry's UI."""
    try:
        body = await request.json()
    except Exception:
        body = None
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Send a JSON object")
    result = record_direct_feedback(db, body)
    if "error" in result:
        print("Feedback not stored:", result["error"], "| body was:", json.dumps(body)[:500])
        raise HTTPException(status_code=result.get("status", 400), detail=result["error"])
    return result

@app.get("/requests")
def get_requests(
    chatbot_name: Optional[str] = None,
    time_range: Optional[str] = None,
    db: Session = Depends(get_db)
):
    query = db.query(RequestLog)

    if chatbot_name:
        query = query.filter(
            RequestLog.chatbot_name == chatbot_name
        )

    now = datetime.now(timezone.utc)

    time_filters = {
        "1h": timedelta(hours=1),
        "24h": timedelta(hours=24),
        "7d": timedelta(days=7),
        "1m": timedelta(days=30)
    }

    if time_range:
        duration = time_filters.get(time_range)

        if duration is None:
            return {"error": "Invalid time range. Use 1h, 24h, 7d, or 1m."}

        start_time = now - duration

        query = query.filter(
            RequestLog.created_at >= start_time
        )

    requests = (
        query
        .order_by(RequestLog.created_at.desc())
        .all()
    )

    return requests

@app.get("/metrics")
def get_metrics(
    chatbot_name: Optional[str] = None,
    time_range: Optional[str] = None,
    db: Session = Depends(get_db)
):
    query = db.query(RequestLog)

    if chatbot_name:
        query = query.filter(
            RequestLog.chatbot_name == chatbot_name
        )

    time_filters = {
        "1h": timedelta(hours=1),
        "24h": timedelta(hours=24),
        "7d": timedelta(days=7),
        "1m": timedelta(days=30)
    }

    if time_range:
        duration = time_filters.get(time_range)

        if duration is None:
            return {"error": "Invalid time range"}

        start_time = datetime.now(timezone.utc) - duration

        query = query.filter(
            RequestLog.created_at >= start_time
        )

    total_requests = query.count()

    avg_latency = query.with_entities(
        func.avg(RequestLog.latency_s)
    ).scalar()

    total_input_tokens = query.with_entities(
        func.sum(RequestLog.input_tokens)
    ).scalar()

    total_output_tokens = query.with_entities(
        func.sum(RequestLog.output_tokens)
    ).scalar()

    failed_requests = query.filter(
        RequestLog.status == "failed"
    ).count()

    def count_true(column):
        return query.filter(column.is_(True)).count()

    return {
        "chatbot_name": chatbot_name or "All Chatbots",
        "time_range": time_range or "All Time",
        "total_requests": total_requests,
        "average_latency_s": round(avg_latency or 0, 2),
        "total_input_tokens": total_input_tokens or 0,
        "total_output_tokens": total_output_tokens or 0,
        "failed_requests": failed_requests,
        "refused_requests": count_true(RequestLog.refused),
        "not_found_requests": count_true(RequestLog.not_found),
        "suspicious_requests": count_true(RequestLog.suspicious_input),
        "personal_data_requests": count_true(RequestLog.personal_data_detected),
        "thumbs_up": query.filter(RequestLog.feedback_rating == "up").count(),
        "thumbs_down": query.filter(RequestLog.feedback_rating == "down").count(),
    }

@app.patch("/requests/{request_id}/review")
def update_review(
    request_id: int,
    review: ReviewUpdate,
    db: Session = Depends(get_db)
):
    if review.status not in REVIEW_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Status must be one of: {', '.join(sorted(REVIEW_STATUSES))}"
        )

    record = db.query(RequestLog).filter(RequestLog.id == request_id).first()

    if not record:
        raise HTTPException(status_code=404, detail="Request not found")

    record.review_status = review.status
    record.review_note = review.note

    db.commit()
    db.refresh(record)

    return {
        "request_id": record.id,
        "review_status": record.review_status,
        "review_note": record.review_note
    }


@app.post("/reclassify")
def reclassify_requests(db: Session = Depends(get_db)):
    """Re-run the detection heuristics on every stored record.

    Use after changing the patterns, or once to backfill rows that were
    saved before a flag existed. Personal-data flags are never cleared,
    because stored text is already masked.
    """
    records = db.query(RequestLog).all()
    changed = 0

    for record in records:
        contexts = None
        if record.contexts:
            try:
                contexts = json.loads(record.contexts)
            except ValueError:
                contexts = record.contexts

        flags = {
            "suspicious_input": detect_suspicious_input(record.question or ""),
            "refused": detect_refusal(record.answer),
            "not_found": detect_not_found(record.answer),
            "empty_retrieval": detect_empty_retrieval(
                {"route": record.route, "contexts": contexts}
            ),
            "personal_data_detected": bool(record.personal_data_detected)
            or detect_personal_data(record.answer),
        }

        for field, value in flags.items():
            if bool(getattr(record, field)) != value:
                setattr(record, field, value)
                changed += 1

    db.commit()

    return {"records": len(records), "flags_changed": changed}


@app.get("/adapters")
def list_adapters():
    return {
        "registered_adapters": adapter_manager.list_adapters()
    }

@app.on_event("startup")
def backfill_flags_on_startup():
    """Re-run detection on stored rows so older records get the new flags."""
    db = SessionLocal()
    try:
        result = reclassify_requests(db)
        print("Detection flags refreshed:", result)
    except Exception as e:
        db.rollback()
        print("Flag backfill skipped:", e)
    finally:
        db.close()


@app.on_event("startup")
async def start_alert_job():
    """Check the alert rules in alert_rules.yaml every minute, in the background."""
    asyncio.create_task(alert_loop())


@app.on_event("startup")
async def start_feedback_sync():
    """Download Henry's thumbs up/down every few minutes (only when HENRY_ADMIN_TOKEN is set)."""
    asyncio.create_task(feedback_sync_loop())
