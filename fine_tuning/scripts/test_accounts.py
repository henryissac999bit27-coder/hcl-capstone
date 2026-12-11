"""Checks the account / session / chat storage (src/accounts.py) on a temporary database. Run: python scripts\\test_accounts.py"""
import sqlite3, sys, tempfile
from contextlib import closing
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.accounts import Accounts, AccountError

fails = []
def check(name, cond):
    print(("[ ok ] " if cond else "[FAIL] ") + name)
    if not cond: fails.append(name)
def raises(fn, status):
    try: fn()
    except AccountError as e: return e.status == status
    return False

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    a = Accounts(Path(d) / "t.db")
    u1, t1 = a.signup("Henry", "Henry@Example.com", "password123")
    check("signup returns user + token, e-mail lower-cased", u1["email"] == "henry@example.com" and t1)
    check("duplicate e-mail refused (409)", raises(lambda: a.signup("X", "henry@example.com", "password123"), 409))
    check("short password refused", raises(lambda: a.signup("X", "x@y.com", "short"), 400))
    check("bad e-mail refused", raises(lambda: a.signup("X", "nope", "password123"), 400))
    with closing(sqlite3.connect(Path(d) / "t.db")) as c:
        stored = c.execute("select password from users").fetchone()[0]
    check("password stored as hash, not plain", stored.startswith("scrypt$") and "password123" not in stored)
    check("token -> user", a.user_for_token(t1)["name"] == "Henry")
    check("unknown token -> None", a.user_for_token("abc") is None)
    u, t2 = a.login("henry@example.com", "password123")
    check("login ok", u["id"] == u1["id"] and a.user_for_token(t2))
    check("wrong password 401", raises(lambda: a.login("henry@example.com", "wrongwrong"), 401))
    check("unknown e-mail 401", raises(lambda: a.login("no@one.com", "password123"), 401))
    for _ in range(5):
        raises(lambda: a.login("lock@me.com", "x"), 401)
    check("locked after 5 wrong attempts (429)", raises(lambda: a.login("lock@me.com", "x"), 429))
    a.logout(t2)
    check("logout kills the token", a.user_for_token(t2) is None and a.user_for_token(t1) is not None)

    s = a.create_session(u1["id"])
    check("new session titled 'New chat'", s["title"] == "New chat")
    r = a.add_exchange(u1["id"], s["id"], "What is zero-shot translation?", "It is ...", None, 1.5)
    r2 = a.add_exchange(u1["id"], s["id"], "hi", "Hello!", "small_talk", 0.0)
    check("first question becomes the title", a.list_sessions(u1["id"])[0]["title"] == "What is zero-shot translation?")
    m = a.messages(u1["id"], s["id"])
    check("4 messages in order", [x["role"] for x in m] == ["user", "assistant", "user", "assistant"] and m[3]["route"] == "small_talk")
    check("history skips small talk", a.history(u1["id"], s["id"]) == [{"role": "user", "content": "What is zero-shot translation?"}, {"role": "assistant", "content": "It is ..."}])

    u2, _ = a.signup("Priya", "priya@example.com", "password456")
    check("other user cannot read the chat (404)", raises(lambda: a.messages(u2["id"], s["id"]), 404))
    check("other user cannot delete the chat (404)", raises(lambda: a.delete_session(u2["id"], s["id"]), 404))
    check("other user cannot write to it (404)", raises(lambda: a.add_exchange(u2["id"], s["id"], "q", "a"), 404))
    check("other user's list is empty", a.list_sessions(u2["id"]) == [])
    a.rename_session(u1["id"], s["id"], "My chat")
    check("rename", a.list_sessions(u1["id"])[0]["title"] == "My chat")
    a.delete_session(u1["id"], s["id"])
    with closing(sqlite3.connect(Path(d) / "t.db")) as c:
        left = c.execute("select count(*) from chats").fetchone()[0]
    check("delete removes session and its messages", a.list_sessions(u1["id"]) == [] and left == 0)
print("\nALL OK" if not fails else f"\n{len(fails)} FAILED")
sys.exit(1 if fails else 0)