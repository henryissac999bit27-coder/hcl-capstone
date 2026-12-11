"""User accounts, chat sessions and saved chats, in one SQLite file (data/app/app.db).

Tables (your notes, plus the few columns the page needs):
  users        id, name, email, password, created_at, last_login
                 `password` holds a salted scrypt HASH ("scrypt$salt$hash"), never the plain password
  sessions     id, uid, title, created_at, updated_at                 one row = one chat shown in the left bar
  chats        id, sid, role, content, created_at, route, latency_s   one row = one message (role: user | assistant)
  auth_tokens  token_hash, uid, created_at, expires_at                the "logged in" cookie (only its hash is stored)

Why SQLite: one file, no server, part of Python, safe with several requests at once (WAL + one write lock).
Every read/write of a session checks that it belongs to the logged-in user (uid), so one user can never open another's chat.
Honest limits: this is a demo-grade login (no e-mail verification, no password reset). Use HTTPS (the tunnel gives it) when other people use it.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

FINE_TUNING_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB = FINE_TUNING_DIR / "data" / "app" / "app.db"
TOKEN_DAYS = 30
MIN_PASSWORD = 8
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    email      TEXT NOT NULL UNIQUE,
    password   TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_login TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,
    uid        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL DEFAULT 'New chat',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_uid ON sessions (uid, updated_at);
CREATE TABLE IF NOT EXISTS chats (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    sid        TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    created_at TEXT NOT NULL,
    route      TEXT,
    latency_s  REAL
);
CREATE INDEX IF NOT EXISTS idx_chats_sid ON chats (sid, id);
CREATE TABLE IF NOT EXISTS auth_tokens (
    token_hash TEXT PRIMARY KEY,
    uid        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
"""


class AccountError(Exception):
    """A message that is safe to show to the user. `status` is the HTTP code the API should answer with."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1)
    return f"scrypt${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_hex, hash_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        dk = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt_hex), n=2 ** 14, r=8, p=1)
        return hmac.compare_digest(dk.hex(), hash_hex)
    except Exception:
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _title_from(question: str) -> str:
    t = re.sub(r"\s+", " ", question).strip()
    return (t[:47] + "...") if len(t) > 50 else (t or "New chat")


class Accounts:
    MAX_FAILS = 5            # wrong passwords in a row for one e-mail ...
    LOCK_SECONDS = 60        # ... lock that e-mail for this long

    def __init__(self, path=None):
        self.path = Path(path or os.getenv("APP_DB") or DEFAULT_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fails: dict[str, list] = {}          # email -> [count, locked_until]
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=15)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        c.execute("PRAGMA journal_mode = WAL")
        return c

    # ------------------------------------------------------------------ users
    @staticmethod
    def _public(row) -> dict:
        return {"id": row["id"], "name": row["name"], "email": row["email"]}

    def signup(self, name: str, email: str, password: str) -> tuple[dict, str]:
        name, email = (name or "").strip(), (email or "").strip().lower()
        if not 1 <= len(name) <= 60:
            raise AccountError("Please enter your name (up to 60 characters).")
        if not EMAIL_RE.match(email) or len(email) > 120:
            raise AccountError("Please enter a valid e-mail address.")
        if len(password or "") < MIN_PASSWORD:
            raise AccountError(f"The password must have at least {MIN_PASSWORD} characters.")
        if len(password) > 200:
            raise AccountError("The password is too long.")
        pw = hash_password(password)
        with self._lock, closing(self._conn()) as c:
            try:
                cur = c.execute("INSERT INTO users (name, email, password, created_at, last_login) VALUES (?,?,?,?,?)",
                                (name, email, pw, _now(), _now()))
                c.commit()
            except sqlite3.IntegrityError:
                raise AccountError("This e-mail is already registered. Please log in.", 409)
            uid = cur.lastrowid
        return {"id": uid, "name": name, "email": email}, self._new_token(uid)

    def login(self, email: str, password: str) -> tuple[dict, str]:
        email = (email or "").strip().lower()
        fail = self._fails.get(email)
        if fail and fail[1] > time.time():
            raise AccountError("Too many wrong attempts. Please wait a minute and try again.", 429)
        with closing(self._conn()) as c:
            row = c.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        ok = verify_password(password or "", row["password"]) if row else (hash_password("x") and False)   # same work if unknown
        if not ok:
            f = self._fails.setdefault(email, [0, 0.0])
            f[0] += 1
            if f[0] >= self.MAX_FAILS:
                f[0], f[1] = 0, time.time() + self.LOCK_SECONDS
            raise AccountError("Wrong e-mail or password.", 401)
        self._fails.pop(email, None)
        with self._lock, closing(self._conn()) as c:
            c.execute("UPDATE users SET last_login = ? WHERE id = ?", (_now(), row["id"]))
            c.commit()
        return self._public(row), self._new_token(row["id"])

    def _new_token(self, uid: int) -> str:
        token = secrets.token_urlsafe(32)
        exp = (datetime.now(timezone.utc) + timedelta(days=TOKEN_DAYS)).isoformat(timespec="seconds")
        with self._lock, closing(self._conn()) as c:
            c.execute("DELETE FROM auth_tokens WHERE expires_at < ?", (_now(),))
            c.execute("INSERT INTO auth_tokens (token_hash, uid, created_at, expires_at) VALUES (?,?,?,?)",
                      (_token_hash(token), uid, _now(), exp))
            c.commit()
        return token

    def user_for_token(self, token: str | None) -> dict | None:
        if not token:
            return None
        with closing(self._conn()) as c:
            row = c.execute("SELECT u.* FROM auth_tokens t JOIN users u ON u.id = t.uid "
                            "WHERE t.token_hash = ? AND t.expires_at > ?", (_token_hash(token), _now())).fetchone()
        return self._public(row) if row else None

    def logout(self, token: str | None) -> None:
        if token:
            with self._lock, closing(self._conn()) as c:
                c.execute("DELETE FROM auth_tokens WHERE token_hash = ?", (_token_hash(token),))
                c.commit()

    # ------------------------------------------------------------------ sessions (the chats in the left bar)
    def create_session(self, uid: int, title: str = "New chat") -> dict:
        sid, now = uuid.uuid4().hex, _now()
        with self._lock, closing(self._conn()) as c:
            c.execute("INSERT INTO sessions (id, uid, title, created_at, updated_at) VALUES (?,?,?,?,?)",
                      (sid, uid, (title or "New chat")[:80], now, now))
            c.commit()
        return {"id": sid, "title": title or "New chat", "created_at": now, "updated_at": now}

    def list_sessions(self, uid: int) -> list[dict]:
        with closing(self._conn()) as c:
            rows = c.execute("SELECT id, title, created_at, updated_at FROM sessions WHERE uid = ? "
                             "ORDER BY updated_at DESC, created_at DESC", (uid,)).fetchall()
        return [dict(r) for r in rows]

    def _owned(self, c, uid: int, sid: str):
        row = c.execute("SELECT * FROM sessions WHERE id = ? AND uid = ?", (sid, uid)).fetchone()
        if row is None:
            raise AccountError("Chat not found.", 404)
        return row

    def messages(self, uid: int, sid: str) -> list[dict]:
        with closing(self._conn()) as c:
            self._owned(c, uid, sid)
            rows = c.execute("SELECT id, role, content, created_at, route, latency_s FROM chats WHERE sid = ? ORDER BY id", (sid,)).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, uid: int, sid: str) -> None:
        with self._lock, closing(self._conn()) as c:
            self._owned(c, uid, sid)
            c.execute("DELETE FROM chats WHERE sid = ?", (sid,))
            c.execute("DELETE FROM sessions WHERE id = ?", (sid,))
            c.commit()

    def rename_session(self, uid: int, sid: str, title: str) -> None:
        title = re.sub(r"\s+", " ", title or "").strip()[:80]
        if not title:
            raise AccountError("The title cannot be empty.")
        with self._lock, closing(self._conn()) as c:
            self._owned(c, uid, sid)
            c.execute("UPDATE sessions SET title = ? WHERE id = ?", (title, sid))
            c.commit()

    def history(self, uid: int, sid: str) -> list[dict]:
        """Earlier turns as [{role, content}] for the model. Quick small-talk and guardrail replies are left out
        (they would only distract it); the server trims this to the last 10 exchanges (src/memory.py)."""
        with closing(self._conn()) as c:
            self._owned(c, uid, sid)
            rows = c.execute("SELECT role, content, route FROM chats WHERE sid = ? ORDER BY id", (sid,)).fetchall()
        out, i = [], 0
        while i + 1 < len(rows):
            a, b = rows[i], rows[i + 1]
            if a["role"] == "user" and b["role"] == "assistant":
                if b["route"] not in ("small_talk", "guardrail"):
                    out += [{"role": "user", "content": a["content"]}, {"role": "assistant", "content": b["content"]}]
                i += 2
            else:
                i += 1
        return out

    def add_exchange(self, uid: int, sid: str, question: str, answer: str, route=None, latency_s=None) -> dict:
        """Save the question and its answer together (a failed model call therefore leaves no half chat). Returns the ids."""
        now = _now()
        with self._lock, closing(self._conn()) as c:
            sess = self._owned(c, uid, sid)
            q = c.execute("INSERT INTO chats (sid, role, content, created_at) VALUES (?,?,?,?)", (sid, "user", question, now)).lastrowid
            a = c.execute("INSERT INTO chats (sid, role, content, created_at, route, latency_s) VALUES (?,?,?,?,?,?)",
                          (sid, "assistant", answer, now, route, latency_s)).lastrowid
            title = sess["title"]
            if title == "New chat":
                title = _title_from(question)
            c.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?", (title, now, sid))
            c.commit()
        return {"user_message_id": q, "message_id": a, "title": title}
