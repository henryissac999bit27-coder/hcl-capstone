from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import uuid

DB_LOCK = threading.Lock()
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PBKDF2_ITERATIONS = 120_000


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(dt: datetime | None = None) -> str:
    return (dt or utc_now()).isoformat()


@contextmanager
def open_connection(db_path: str | Path):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path) -> None:
    """Create SQLite tables for users, sessions, conversations, and messages if missing."""
    with DB_LOCK:
        with open_connection(db_path) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources_json TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    stopped INTEGER NOT NULL DEFAULT 0,
                    feedback TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
                    ON conversations(user_id, updated_at DESC);

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
                    ON messages(conversation_id, created_at ASC);
                """
            )


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iter_str, salt, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
    except (ValueError, TypeError):
        return False

    actual_hex = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    ).hex()
    return hmac.compare_digest(actual_hex, expected_hex)


def create_user(db_path: str | Path, name: str, email: str, password: str) -> dict:
    """Register a new user account in SQLite."""
    clean_name = (name or "").strip()
    clean_email = (email or "").strip().lower()
    if not clean_name:
        raise ValueError("Name is required.")
    if not EMAIL_RE.match(clean_email):
        raise ValueError("Please enter a valid email address.")
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    init_db(db_path)
    user_id = str(uuid.uuid4())
    now = utc_iso()
    pw_hash = hash_password(password)

    with DB_LOCK:
        try:
            with open_connection(db_path) as conn:
                conn.execute(
                    "INSERT INTO users (id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (user_id, clean_name, clean_email, pw_hash, now),
                )
        except sqlite3.IntegrityError as error:
            raise ValueError("An account with this email already exists.") from error

    return {"id": user_id, "name": clean_name, "email": clean_email, "created_at": now}


def authenticate_user(db_path: str | Path, email: str, password: str) -> dict:
    """Verify email and password and return user metadata."""
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        raise ValueError("Email and password are required.")

    init_db(db_path)
    with DB_LOCK:
        with open_connection(db_path) as conn:
            row = conn.execute(
                "SELECT id, name, email, password_hash, created_at FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()

    if row is None or not verify_password(password, row["password_hash"]):
        raise ValueError("Invalid email or password.")

    return {
        "id": row["id"],
        "name": row["name"],
        "email": row["email"],
        "created_at": row["created_at"],
    }


def create_session(db_path: str | Path, user_id: str, ttl_days: int = 30) -> str:
    """Create and persist a login session token."""
    init_db(db_path)
    token = secrets.token_urlsafe(32)
    now = utc_now()
    expires = now + timedelta(days=ttl_days)
    with DB_LOCK:
        with open_connection(db_path) as conn:
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, user_id, utc_iso(now), utc_iso(expires)),
            )
    return token


def get_user_by_session(db_path: str | Path, token: str | None) -> dict | None:
    """Resolve an active session token into its user dict, or None if invalid/expired."""
    if not token:
        return None
    init_db(db_path)
    with DB_LOCK:
        with open_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT u.id, u.name, u.email, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
            if row is None:
                return None
            expires_at = datetime.fromisoformat(row["expires_at"])
            if expires_at <= utc_now():
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                return None
    return {"id": row["id"], "name": row["name"], "email": row["email"]}


def delete_session(db_path: str | Path, token: str | None) -> None:
    """Revoke a session token on sign out."""
    if not token:
        return
    init_db(db_path)
    with DB_LOCK:
        with open_connection(db_path) as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))


def summarize_title(question: str) -> str:
    cleaned = " ".join((question or "").strip().split())
    if not cleaned:
        return "New conversation"
    return cleaned if len(cleaned) <= 56 else cleaned[:53].rstrip() + "..."


def create_conversation(
    db_path: str | Path,
    user_id: str,
    title: str = "New conversation",
    conversation_id: str | None = None,
) -> dict:
    """Create a conversation record owned by user_id."""
    init_db(db_path)
    conv_id = conversation_id or str(uuid.uuid4())
    now = utc_iso()
    clean_title = (title or "").strip() or "New conversation"
    with DB_LOCK:
        with open_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, user_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conv_id, user_id, clean_title, now, now),
            )
    return {
        "id": conv_id,
        "user_id": user_id,
        "title": clean_title,
        "created_at": now,
        "updated_at": now,
        "message_count": 0,
    }


def list_conversations(db_path: str | Path, user_id: str) -> list[dict]:
    """List saved conversations for a user ordered by most recent activity."""
    init_db(db_path)
    with DB_LOCK:
        with open_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.user_id = ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                """,
                (user_id,),
            ).fetchall()
    return [dict(row) for row in rows]


def row_to_message(row: sqlite3.Row) -> dict:
    return {
        "message_id": row["id"],
        "conversation_id": row["conversation_id"],
        "question": row["question"],
        "answer": row["answer"],
        "sources": json.loads(row["sources_json"] or "[]"),
        "retrieval_mode": row["retrieval_mode"],
        "stopped": bool(row["stopped"]),
        "feedback": row["feedback"],
        "created_at": row["created_at"],
    }


def get_conversation(db_path: str | Path, user_id: str, conversation_id: str) -> dict | None:
    """Load a conversation and all of its stored messages."""
    init_db(db_path)
    with DB_LOCK:
        with open_connection(db_path) as conn:
            conv = conn.execute(
                "SELECT id, user_id, title, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if conv is None:
                return None
            rows = conn.execute(
                """
                SELECT id, conversation_id, question, answer, sources_json,
                       retrieval_mode, stopped, feedback, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
    return {
        "id": conv["id"],
        "title": conv["title"],
        "created_at": conv["created_at"],
        "updated_at": conv["updated_at"],
        "messages": [row_to_message(row) for row in rows],
    }


def delete_conversation(db_path: str | Path, user_id: str, conversation_id: str) -> bool:
    """Delete a user's conversation and its messages."""
    init_db(db_path)
    with DB_LOCK:
        with open_connection(db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            )
    return cursor.rowcount > 0


def get_conversation_history(
    db_path: str | Path,
    user_id: str,
    conversation_id: str | None,
    max_turns: int = 10,
) -> list[dict]:
    """Return recent completed user/assistant turns for chat memory."""
    if not conversation_id:
        return []
    conv = get_conversation(db_path, user_id, conversation_id)
    if conv is None:
        return []
    turns = []
    for msg in conv["messages"]:
        if msg["stopped"]:
            continue
        turns.append({"role": "user", "content": msg["question"]})
        if msg["answer"]:
            turns.append({"role": "assistant", "content": msg["answer"]})
    return turns[-(max_turns * 2):]


def add_message(
    db_path: str | Path,
    user_id: str,
    conversation_id: str | None,
    message_id: str,
    question: str,
    answer: str,
    sources: list[dict],
    retrieval_mode: str,
    stopped: bool = False,
) -> dict:
    """Persist a Q&A turn in SQLite, auto-creating/titling its conversation if needed."""
    init_db(db_path)
    now = utc_iso()
    conv_id = conversation_id or str(uuid.uuid4())
    auto_title = summarize_title(question)

    with DB_LOCK:
        with open_connection(db_path) as conn:
            conv = conn.execute(
                "SELECT id, title FROM conversations WHERE id = ? AND user_id = ?",
                (conv_id, user_id),
            ).fetchone()
            if conv is None:
                conn.execute(
                    """
                    INSERT INTO conversations (id, user_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (conv_id, user_id, auto_title, now, now),
                )
            else:
                new_title = auto_title if conv["title"] == "New conversation" else conv["title"]
                conn.execute(
                    "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                    (new_title, now, conv_id),
                )

            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, question, answer, sources_json,
                    retrieval_mode, stopped, feedback, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    message_id,
                    conv_id,
                    question,
                    answer,
                    json.dumps(sources, ensure_ascii=False),
                    retrieval_mode,
                    1 if stopped else 0,
                    now,
                ),
            )

    return {
        "message_id": message_id,
        "conversation_id": conv_id,
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieval_mode": retrieval_mode,
        "stopped": stopped,
        "feedback": None,
        "created_at": now,
    }


def update_message_feedback(
    db_path: str | Path,
    message_id: str,
    feedback: str | None,
    user_id: str | None = None,
) -> bool:
    """Update like/dislike feedback on a stored SQLite message."""
    if feedback not in {"like", "dislike", None}:
        raise ValueError("feedback must be 'like', 'dislike', or null.")
    init_db(db_path)
    with DB_LOCK:
        with open_connection(db_path) as conn:
            if user_id:
                cursor = conn.execute(
                    """
                    UPDATE messages
                    SET feedback = ?
                    WHERE id = ?
                      AND conversation_id IN (
                        SELECT id FROM conversations WHERE user_id = ?
                      )
                    """,
                    (feedback, message_id, user_id),
                )
            else:
                cursor = conn.execute(
                    "UPDATE messages SET feedback = ? WHERE id = ?",
                    (feedback, message_id),
                )
    return cursor.rowcount > 0
