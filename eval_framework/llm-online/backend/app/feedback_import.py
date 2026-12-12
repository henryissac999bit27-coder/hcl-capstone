"""Import thumbs up/down that a chatbot team stores on their own side (Henry's /feedback/export).

Two ways in:
  * automatic: while HENRY_ADMIN_TOKEN is set in backend/.env, the backend downloads
    https://<henry address>/feedback/export?format=csv every FEEDBACK_SYNC_MINUTES (default 10).
    The address is taken from HENRY_ENDPOINT (the /ask part is removed), or from
    HENRY_FEEDBACK_URL if you set it.
  * manual: a CSV file Henry sends you ->  python import_feedback.py feedback.csv   (run in backend/)

Each feedback row becomes one request on the dashboard (chatbot "henry") with its rating and
reason, so it shows on Live requests and Feedback and counts for the "Unhappy users" alert.
Rows with route = small_talk are skipped (Henry asked for that). Importing the same row again
only updates it (a user may change their vote), so syncing repeatedly is safe.
"""
from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from typing import Optional

import httpx
from fastapi import APIRouter, HTTPException

from .database import SessionLocal
from .models import RequestLog

router = APIRouter(tags=["feedback import"])

ID_COLUMNS = ("id", "feedback_id")
TIME_COLUMNS = ("created_at", "timestamp", "time", "ts", "date")
SKIP_ROUTES = {"small_talk"}


def _first(row: dict, names) -> Optional[str]:
    for n in names:
        v = row.get(n)
        if v not in (None, ""):
            return str(v)
    return None


def _rating(value) -> Optional[str]:
    v = str(value or "").strip().lower()
    if v in ("1", "+1", "1.0", "up", "like", "liked", "thumbs_up", "positive", "👍"):
        return "up"
    if v in ("-1", "-1.0", "down", "dislike", "disliked", "thumbs_down", "negative", "👎"):
        return "down"
    return None


def _time(value) -> datetime:
    """Any ISO time or epoch seconds -> naive UTC (how the database stores created_at)."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if not value:
        return now
    try:
        if str(value).replace(".", "", 1).isdigit():
            return datetime.fromtimestamp(float(value), tz=timezone.utc).replace(tzinfo=None)
        d = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        return d.astimezone(timezone.utc).replace(tzinfo=None) if d.tzinfo else d
    except ValueError:
        return now


def import_rows(db, rows: list[dict], chatbot_name: str = "henry") -> dict:
    # Imported here (not at the top) because main.py imports this module.
    from .main import detect_not_found, detect_personal_data, detect_refusal, detect_suspicious_input, mask_personal_data

    added = updated = skipped_small_talk = skipped_bad = 0
    for row in rows:
        row = {(k or "").strip().lower(): v for k, v in row.items()}
        rating = _rating(row.get("rating"))
        question = (row.get("question") or "").strip()
        if (row.get("route") or "").strip().lower() in SKIP_ROUTES:
            skipped_small_talk += 1
            continue
        if not rating or not question:
            skipped_bad += 1
            continue
        answer = row.get("answer") or ""
        ext = _first(row, ID_COLUMNS)
        if not ext:   # no id column: use the content as the identity
            ext = hashlib.sha1("|".join([_first(row, TIME_COLUMNS) or "", question, answer]).encode()).hexdigest()[:16]
        external_id = f"{chatbot_name}:{ext}"

        log = db.query(RequestLog).filter(RequestLog.external_id == external_id).first()
        if not log:   # the same vote may already have arrived directly via POST /feedback
            log = _find_unlinked(db, chatbot_name, question, answer)
            if log:
                log.external_id = external_id
        if log:
            if log.feedback_rating != rating or (log.feedback_comment or "") != (row.get("reason") or ""):
                log.feedback_rating, log.feedback_comment = rating, row.get("reason") or None
                updated += 1
            continue
        db.add(RequestLog(
            chatbot_name=chatbot_name,
            external_id=external_id,
            question=mask_personal_data(question),
            answer=mask_personal_data(answer),
            route=row.get("route") or None,
            trace=json.dumps({"source": f"imported from {chatbot_name}'s feedback export",
                              "adapter_run": row.get("adapter_run"),
                              "normalized_question": row.get("normalized_question")}),
            feedback_rating=rating,
            feedback_comment=row.get("reason") or None,
            status="success",
            created_at=_time(_first(row, TIME_COLUMNS)),
            suspicious_input=detect_suspicious_input(question),
            refused=detect_refusal(answer),
            not_found=detect_not_found(answer),
            personal_data_detected=detect_personal_data(answer),
        ))
        added += 1
    db.commit()
    return {"added": added, "updated": updated, "skipped_small_talk": skipped_small_talk, "skipped_unreadable": skipped_bad}


def _find_unlinked(db, chatbot_name, question, answer):
    """Latest row for this chatbot with the same question (and answer, if known) not yet linked to an export row."""
    from .main import mask_personal_data
    q = db.query(RequestLog).filter(RequestLog.chatbot_name == chatbot_name, RequestLog.external_id.is_(None),
                                    RequestLog.question == mask_personal_data(question))
    if answer:
        q = q.filter(RequestLog.answer == mask_personal_data(answer))
    return q.order_by(RequestLog.id.desc()).first()


def record_direct_feedback(db, body: dict) -> dict:
    """POST /feedback. Accepts
         {"request_id": 12, "rating": "up", "comment": "..."}                 (id from our /ask or /chat)
         {"question": "...", "answer": "...", "rating": 1, "reason": "...",  (straight from a chatbot UI)
          "chatbot_name": "henry", "route": "...", "id": "<their feedback id>"}
       rating may be up/down, 1/-1, true/false. Returns {"error": ..., "status": ...} when unusable."""
    body = {str(k).strip().lower(): v for k, v in body.items()}
    raw = body.get("rating", body.get("vote", body.get("feedback", body.get("thumbs"))))
    if raw is True: raw = "up"
    if raw is False: raw = "down"
    rating = _rating(raw)
    if not rating:
        return {"error": f"rating must be up/down or 1/-1 (got {raw!r})", "status": 400}
    comment = body.get("comment") or body.get("reason") or None
    chatbot_name = (body.get("chatbot_name") or body.get("chatbot") or "henry").strip().lower()
    question = str(body.get("question") or body.get("query") or "").strip()
    answer = str(body.get("answer") or body.get("response") or "")

    if str(body.get("route") or "").strip().lower() in SKIP_ROUTES:
        return {"message": "small_talk vote ignored", "stored": False}

    log = None
    rid = body.get("request_id")
    if rid not in (None, ""):
        try:
            log = db.query(RequestLog).filter(RequestLog.id == int(rid)).first()
        except (TypeError, ValueError):
            log = None
    ext = _first(body, ("feedback_id", "id"))
    external_id = f"{chatbot_name}:{ext}" if ext else None
    if not log and external_id:
        log = db.query(RequestLog).filter(RequestLog.external_id == external_id).first()
    if not log and question:
        log = _find_unlinked(db, chatbot_name, question, answer)
    if log:
        log.feedback_rating, log.feedback_comment = rating, comment
        if external_id and not log.external_id:
            log.external_id = external_id
        db.commit()
        return {"message": "Feedback recorded successfully", "request_id": log.id, "rating": rating}
    if not question:
        return {"error": "unknown request_id and no question given, so the vote can't be matched", "status": 404}

    from .main import detect_not_found, detect_personal_data, detect_refusal, detect_suspicious_input, mask_personal_data
    log = RequestLog(
        chatbot_name=chatbot_name, external_id=external_id,
        question=mask_personal_data(question), answer=mask_personal_data(answer),
        route=body.get("route") or None,
        trace=json.dumps({"source": f"vote sent directly by {chatbot_name}'s UI", "adapter_run": body.get("adapter_run")}),
        feedback_rating=rating, feedback_comment=comment, status="success",
        created_at=_time(_first(body, TIME_COLUMNS)),
        suspicious_input=detect_suspicious_input(question), refused=detect_refusal(answer),
        not_found=detect_not_found(answer), personal_data_detected=detect_personal_data(answer),
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return {"message": "Feedback recorded successfully", "request_id": log.id, "rating": rating}


def import_csv_text(db, text: str, chatbot_name: str = "henry") -> dict:
    return import_rows(db, list(csv.DictReader(io.StringIO(text.lstrip("﻿")))), chatbot_name)


def _henry_export_url() -> Optional[str]:
    url = os.getenv("HENRY_FEEDBACK_URL")
    if url:
        return url
    endpoint = os.getenv("HENRY_ENDPOINT")
    if not endpoint:
        return None
    base = endpoint.rstrip("/")
    if base.endswith("/ask"):
        base = base[: -len("/ask")]
    return f"{base}/feedback/export?format=csv"


def sync_henry() -> dict:
    url, token = _henry_export_url(), os.getenv("HENRY_ADMIN_TOKEN")
    if not url or not token:
        raise RuntimeError("set HENRY_ENDPOINT and HENRY_ADMIN_TOKEN in backend/.env")
    response = httpx.get(url, headers={"X-Admin-Token": token}, timeout=60)
    response.raise_for_status()
    db = SessionLocal()
    try:
        return import_csv_text(db, response.text, "henry")
    finally:
        db.close()


async def feedback_sync_loop():
    """Started from main.py. Does nothing until HENRY_ADMIN_TOKEN is set."""
    while True:
        minutes = float(os.getenv("FEEDBACK_SYNC_MINUTES", "10"))
        if os.getenv("HENRY_ADMIN_TOKEN"):
            try:
                result = await asyncio.to_thread(sync_henry)
                if result["added"] or result["updated"]:
                    print("Henry feedback sync:", result)
            except Exception as e:      # tunnel off, wrong token, ...: try again next time
                print("Henry feedback sync failed:", e)
        await asyncio.sleep(minutes * 60)


@router.post("/feedback/sync/henry")
def sync_henry_now():
    """Download Henry's feedback export now (handy for testing)."""
    try:
        return sync_henry()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Henry feedback sync failed: {e}")
