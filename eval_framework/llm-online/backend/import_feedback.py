"""Import a feedback CSV that a chatbot team sent you.

Run in the backend folder (venv active):
    python import_feedback.py feedback.csv
    python import_feedback.py feedback.csv --chatbot henry     (default: henry)

Safe to run again on a newer CSV: rows already imported are only updated.
"""
import argparse
import sys

from app.main import SessionLocal  # also creates/updates the database tables
from app.feedback_import import import_csv_text

ap = argparse.ArgumentParser()
ap.add_argument("csv_file")
ap.add_argument("--chatbot", default="henry")
a = ap.parse_args()

try:
    text = open(a.csv_file, encoding="utf-8-sig").read()
except FileNotFoundError:
    sys.exit(f"file not found: {a.csv_file}")

db = SessionLocal()
try:
    print(import_csv_text(db, text, a.chatbot))
finally:
    db.close()
