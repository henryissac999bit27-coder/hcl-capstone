"""Convert a question file from another team into our question-set format.

Example (Henry's 100 questions, run from the eval_framework folder):
    python src/golden/convert_external.py --input qa_eval_100.jsonl --out golden/henry_100.jsonl

Expected input: one JSON object per line with at least
    id, question, reference_answer
and optionally history, answerable, style, evidence [{source_doc, location}], chunk_id.

Mapping:
    style "abstention" (or answerable=false) -> category unanswerable
    style "table"                            -> category table
    anything else                            -> category factual, subcategory = the style
Difficulty is "unrated" and split is "custom" (custom sets are checked less strictly
than the golden dev/test sets). Then add the file to question_sets.yaml to see it in the dashboard.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from schemas import GoldenItem  # noqa: E402


def convert(row: dict) -> dict:
    style = (row.get("style") or "").strip().lower() or "unspecified"
    answerable = bool(row.get("answerable", True)) and style != "abstention"
    if not answerable:
        category, sub = "unanswerable", "missing_info"
    elif style == "table":
        category, sub = "table", "lookup"
    else:
        category, sub = "factual", style
    evidence = []
    for e in row.get("evidence") or []:
        loc = e.get("location") or "unknown"
        if row.get("chunk_id"):
            loc = f"{loc} (chunk {row['chunk_id']})"
        evidence.append({"source_doc": e.get("source_doc") or "unknown", "location": loc, "text": e.get("text") or ""})
    item = {
        "id": str(row["id"]),
        "question": row["question"],
        "history": row.get("history") or [],
        "reference_answer": row["reference_answer"],
        "difficulty": row.get("difficulty") or "unrated",
        "category": category,
        "subcategory": sub,
        "expected_route": row.get("expected_route") or "retrieve",
        "answerable": answerable,
        "evidence": evidence,
        "split": "custom",
    }
    GoldenItem.model_validate(item)       # stop on a bad line
    return item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.input, encoding="utf-8-sig") if line.strip()]
    items = [convert(r) for r in rows]
    with open(a.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    cats = {}
    for it in items:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    print(f"wrote {len(items)} questions to {a.out}: {cats}")
    flagged = sum(1 for r in rows if r.get("in_training") is False)
    if flagged:
        print(f"note: {flagged} of {len(rows)} rows say in_training=false")


if __name__ == "__main__":
    main()
