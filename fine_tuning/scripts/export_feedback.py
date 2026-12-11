"""Export the thumbs up / down feedback to CSV and JSONL and print a summary. Runs on the laptop, needs no server.

    python scripts/export_feedback.py                        # writes results/feedback_<date>.csv and .jsonl
    python scripts/export_feedback.py --rating -1            # only thumbs down (for error analysis)
    python scripts/export_feedback.py --since 2026-12-03     # only newer rows
    python scripts/export_feedback.py --source ui            # only the chat page (not Priya's framework)
    python scripts/export_feedback.py --db D:\\somewhere\\feedback.db

CSV columns: id, created_at, updated_at, source, session_id, message_id, rating (1 up / -1 down), reason, comment,
question, normalized_question, answer, history_json, route, latency_s, system, adapter_run.
normalized_question (lower case, no punctuation) is meant for matching a row with a golden-dataset question.
Open the CSV in Excel: it has a BOM, so accents and symbols display correctly.
"""
import argparse
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.feedback_store import DEFAULT_DB, FeedbackStore, rows_to_csv, rows_to_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--out", default=str(HERE.parent / "results"), help="folder for the export files")
    ap.add_argument("--since", help="only rows created on/after this date or timestamp, e.g. 2026-12-03")
    ap.add_argument("--source", help="ui (chat page) or eval (evaluation framework)")
    ap.add_argument("--rating", type=int, choices=[1, -1], help="1 = thumbs up only, -1 = thumbs down only")
    a = ap.parse_args()

    if not Path(a.db).exists():
        sys.exit(f"No feedback database at {a.db}. It is created when the server starts; nobody has rated anything yet.")
    st = FeedbackStore(a.db)
    rows = st.export_rows(since=a.since, source=a.source, rating=a.rating)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = date.today().isoformat() + ("_down" if a.rating == -1 else "_up" if a.rating == 1 else "")
    (out / f"feedback_{tag}.csv").write_text(rows_to_csv(rows), encoding="utf-8")
    (out / f"feedback_{tag}.jsonl").write_text(rows_to_jsonl(rows), encoding="utf-8")

    s = st.stats(a.source)
    print(f"{len(rows)} rows exported to {out}\\feedback_{tag}.csv / .jsonl")
    print(f"\nAll feedback{' from ' + a.source if a.source else ''}: {s['total']} ratings, {s['up']} up, {s['down']} down"
          + (f", thumbs-up rate {s['up_rate']:.0%}" if s["up_rate"] is not None else ""))
    for title, key in (("by route", "by_route"), ("by system", "by_system"), ("by adapter run", "by_adapter_run")):
        print(f"  {title}:")
        for k, v in s[key].items():
            print(f"    {k:<28} {v['total']:>4}  (up {v['up']}, down {v['down']}, up-rate {v['up_rate']:.0%})")
    if s["thumbs_down_reasons"]:
        print("  thumbs-down reasons:", ", ".join(f"{k}={n}" for k, n in s["thumbs_down_reasons"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
