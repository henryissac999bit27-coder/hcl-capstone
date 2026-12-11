r"""Look inside the SQLite databases.  Run from fine_tuning:

  python scripts\show_db.py                       tables of data\app\app.db with row counts and columns
  python scripts\show_db.py --table users         first 20 rows of a table (password hashes are hidden)
  python scripts\show_db.py --table chats --limit 50
  python scripts\show_db.py --db data\feedback\feedback.db     the thumbs up/down database instead
"""
import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--db", default=str(ROOT / "data" / "app" / "app.db"))
ap.add_argument("--table")
ap.add_argument("--limit", type=int, default=20)
a = ap.parse_args()
if not Path(a.db).exists():
    raise SystemExit(f"{a.db} does not exist yet (start the server once and sign up).")

def show(v):
    s = str(v).replace("\n", " ")
    return s if len(s) <= 60 else s[:57] + "..."

with closing(sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)) as c:
    c.row_factory = sqlite3.Row
    print("database:", a.db)
    if not a.table:
        for (name,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
            n = c.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            cols = ", ".join(r["name"] for r in c.execute(f'PRAGMA table_info("{name}")'))
            print(f"\n{name}  ({n} rows)\n  {cols}")
    else:
        if not c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (a.table,)).fetchone():
            raise SystemExit(f"no table '{a.table}'")
        rows = c.execute(f'SELECT * FROM "{a.table}" ORDER BY 1 DESC LIMIT ?', (a.limit,)).fetchall()
        if not rows:
            raise SystemExit("(empty)")
        cols = rows[0].keys()
        hide = {"password", "token_hash"}
        print(" | ".join(cols))
        for r in rows:
            print(" | ".join("***" if k in hide else show(r[k]) for k in cols))
