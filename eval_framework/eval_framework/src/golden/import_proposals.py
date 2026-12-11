"""Turn ACCEPTED golden-question proposals (from the dashboard) into golden JSONL lines.

  python src/golden/import_proposals.py --backend http://127.0.0.1:8000 \
      --existing golden/golden_dev.jsonl ../PRIVATE_golden_test.jsonl \
      --split dev --out golden/golden_additions.jsonl

New ids continue after the highest id in the --existing files (q_151, q_152, ...).
Every line is validated with the same GoldenItem schema as the rest of the golden set;
proposals that fail (e.g. missing evidence for a document question) are listed and skipped.
Review the output file, then append it to the golden file you want (and re-run the validator).
"""
from __future__ import annotations
import argparse, json, os, re, sys

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from schemas import GoldenItem


def max_id(paths):
    best = 0
    for p in paths:
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            m = re.search(r'"id"\s*:\s*"q_(\d+)"', line)
            if m:
                best = max(best, int(m.group(1)))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=os.environ.get("MONITORING_BACKEND", "http://127.0.0.1:8000"))
    ap.add_argument("--existing", nargs="+", required=True, help="golden files whose ids must not be reused")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--out", default="golden/golden_additions.jsonl")
    a = ap.parse_args()

    proposals = requests.get(f"{a.backend.rstrip('/')}/golden/proposals", params={"status": "accepted"}, timeout=30).json()
    next_id = max_id(a.existing + [a.out]) + 1
    ok, bad = [], []
    for p in proposals:
        line = {
            "id": f"q_{next_id:03d}",
            "question": p["question"],
            "history": [],
            "reference_answer": p["reference_answer"],
            "difficulty": p["difficulty"],
            "category": p["category"],
            "subcategory": p.get("subcategory") or "",
            "expected_route": p.get("expected_route") or ("retrieve" if p["answerable"] else "direct_answer"),
            "answerable": p["answerable"],
            "evidence": p.get("evidence") or [],
            "split": a.split,
        }
        try:
            GoldenItem.model_validate(line)
        except Exception as e:
            bad.append((p["id"], str(e).splitlines()[-1]))
            continue
        ok.append((p["id"], line))
        next_id += 1

    with open(a.out, "a", encoding="utf-8") as f:
        for pid, line in ok:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            # mark it so it is never imported twice
            requests.patch(f"{a.backend.rstrip('/')}/golden/proposals/{pid}",
                           json={"status": "imported", "reviewer_note": f"added as {line['id']} ({a.split})"},
                           timeout=30)
    print(f"wrote {len(ok)} new golden items to {a.out}")
    for pid, why in bad:
        print(f"  skipped proposal {pid}: {why}")


if __name__ == "__main__":
    main()
