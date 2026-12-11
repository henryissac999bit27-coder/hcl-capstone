"""Thumbs up / thumbs down feedback, stored in one SQLite file.

Why SQLite: it is a single file (data/feedback/feedback.db), needs no server, is part of Python, is safe when several
requests arrive at once, and can be queried or exported to CSV. One row = one rated answer.

  record(...)      save / change / remove a rating (same session + message = same row, so changing your mind updates it)
  stats(...)       counts and thumbs-up rate, overall and by route / system / reason
  export_rows(...) all rows, ready for CSV or JSONL (used by scripts/export_feedback.py and GET /feedback/export)

The row stores the question, the answer text and the earlier turns, so it is useful on its own (no need to match
it with a log). Rows posted from the chat page are NOT verified: anyone who can open the page can post anything, so
treat the data as user opinion, not as ground truth.
"""
from __future__ import annotations

import hmac
import json
import os
import re
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

FINE_TUNING_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB = FINE_TUNING_DIR / "data" / "feedback" / "feedback.db"
REASONS = ("wrong", "made_up", "incomplete", "off_topic", "other")

COLUMNS = ["id", "created_at", "updated_at", "source", "session_id", "message_id", "rating", "reason", "comment",
           "question", "normalized_question", "answer", "history_json", "route", "latency_s", "system", "adapter_run"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    source        TEXT NOT NULL DEFAULT 'ui',
    session_id    TEXT NOT NULL,
    message_id    TEXT NOT NULL,
    rating        INTEGER NOT NULL CHECK (rating IN (1, -1)),
    reason        TEXT,
    comment       TEXT,
    question      TEXT NOT NULL,
    normalized_question TEXT NOT NULL,
    answer        TEXT NOT NULL,
    history_json  TEXT,
    route         TEXT,
    latency_s     REAL,
    system        TEXT,
    adapter_run   TEXT,
    UNIQUE (session_id, message_id)
);
CREATE INDEX IF NOT EXISTS idx_feedback_rating ON feedback (rating);
CREATE INDEX IF NOT EXISTS idx_feedback_nq ON feedback (normalized_question);
"""


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class FeedbackIn(BaseModel):
    """Body of POST /feedback."""
    session_id: str = Field(min_length=1, max_length=80)
    message_id: str = Field(min_length=1, max_length=80)
    rating: Literal[1, 0, -1]                              # 1 = thumbs up, -1 = thumbs down, 0 = take my rating back
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=12000)
    reason: Optional[Literal["wrong", "made_up", "incomplete", "off_topic", "other"]] = None
    comment: Optional[str] = Field(default=None, max_length=1000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=40)
    route: Optional[str] = Field(default=None, max_length=40)
    latency_s: Optional[float] = Field(default=None, ge=0, le=100000)
    source: str = Field(default="ui", pattern=r"^[a-z0-9_\-]{1,30}$")   # "ui" for the chat page; Priya's framework may use "eval"


def normalize_question(text: str) -> str:
    """lower case, no punctuation, single spaces: use it to match a feedback row with a golden-dataset question."""
    t = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", t).strip()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_admin(supplied: Optional[str], expected: Optional[str] = None) -> bool:
    """Export / stats need the admin token (env FEEDBACK_ADMIN_TOKEN). No token configured = always refuse."""
    expected = expected if expected is not None else os.getenv("FEEDBACK_ADMIN_TOKEN", "")
    if not expected or not supplied:
        return False
    return hmac.compare_digest(supplied.encode(), expected.encode())


class FeedbackStore:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("FEEDBACK_DB") or DEFAULT_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")               # readers (export) never block the writer
        return c

    # ------------------------------------------------------------------ write
    def record(self, fb: FeedbackIn, system: Optional[str] = None, adapter_run: Optional[str] = None) -> dict:
        """Insert or update the rating for (session_id, message_id); rating 0 removes it."""
        with self._lock, closing(self._conn()) as c:
            if fb.rating == 0:
                n = c.execute("DELETE FROM feedback WHERE session_id=? AND message_id=?",
                              (fb.session_id, fb.message_id)).rowcount
                c.commit()
                return {"status": "removed" if n else "nothing_to_remove", "total": self._total(c)}
            reason = fb.reason if fb.rating == -1 else None        # a reason only makes sense for a thumbs down
            ts = now()
            c.execute(
                """INSERT INTO feedback (created_at, updated_at, source, session_id, message_id, rating, reason, comment,
                       question, normalized_question, answer, history_json, route, latency_s, system, adapter_run)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(session_id, message_id) DO UPDATE SET
                       updated_at=excluded.updated_at, rating=excluded.rating, reason=excluded.reason,
                       comment=excluded.comment""",
                (ts, ts, fb.source, fb.session_id, fb.message_id, fb.rating, reason, fb.comment,
                 fb.question, normalize_question(fb.question), fb.answer,
                 json.dumps([t.model_dump() for t in fb.history], ensure_ascii=False) if fb.history else None,
                 fb.route, fb.latency_s, system, adapter_run))
            c.commit()
            row_id = c.execute("SELECT id FROM feedback WHERE session_id=? AND message_id=?",
                               (fb.session_id, fb.message_id)).fetchone()["id"]
            return {"status": "saved", "id": row_id, "total": self._total(c)}

    # ------------------------------------------------------------------ read
    @staticmethod
    def _total(c) -> int:
        return c.execute("SELECT COUNT(*) AS n FROM feedback").fetchone()["n"]

    def stats(self, source: Optional[str] = None) -> dict:
        where, args = ("WHERE source=?", [source]) if source else ("", [])
        with closing(self._conn()) as c:
            def group(col):
                rows = c.execute(f"SELECT COALESCE({col}, '(none)') AS k, COUNT(*) AS n, "
                                 f"SUM(rating=1) AS up, SUM(rating=-1) AS down FROM feedback {where} GROUP BY k "
                                 f"ORDER BY n DESC", args).fetchall()
                return {r["k"]: {"total": r["n"], "up": r["up"], "down": r["down"],
                                 "up_rate": round(r["up"] / r["n"], 3)} for r in rows}
            t = c.execute(f"SELECT COUNT(*) AS n, COALESCE(SUM(rating=1),0) AS up, COALESCE(SUM(rating=-1),0) AS down "
                          f"FROM feedback {where}", args).fetchone()
            reasons = c.execute(f"SELECT COALESCE(reason, '(none)') AS k, COUNT(*) AS n FROM feedback "
                                f"{where + ' AND' if where else 'WHERE'} rating=-1 GROUP BY k ORDER BY n DESC", args).fetchall()
            return {"total": t["n"], "up": t["up"], "down": t["down"],
                    "up_rate": round(t["up"] / t["n"], 3) if t["n"] else None,
                    "by_route": group("route"), "by_system": group("system"), "by_adapter_run": group("adapter_run"),
                    "thumbs_down_reasons": {r["k"]: r["n"] for r in reasons}}

    def export_rows(self, since: Optional[str] = None, source: Optional[str] = None,
                    rating: Optional[int] = None) -> list[dict]:
        cond, args = [], []
        if since:
            cond.append("created_at >= ?"); args.append(since)
        if source:
            cond.append("source = ?"); args.append(source)
        if rating in (1, -1):
            cond.append("rating = ?"); args.append(rating)
        q = f"SELECT {', '.join(COLUMNS)} FROM feedback" + (" WHERE " + " AND ".join(cond) if cond else "") + " ORDER BY id"
        with closing(self._conn()) as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]


def rows_to_csv(rows: list[dict]) -> str:
    """CSV text with a BOM so Excel shows accents/symbols correctly."""
    import csv
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return "﻿" + buf.getvalue()


def rows_to_jsonl(rows: list[dict]) -> str:
    out = []
    for r in rows:
        r = dict(r)
        r["history"] = json.loads(r.pop("history_json")) if r.get("history_json") else []
        out.append(json.dumps(r, ensure_ascii=False))
    return "\n".join(out) + ("\n" if out else "")
