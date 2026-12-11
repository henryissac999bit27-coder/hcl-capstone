"""Stratified evaluation subset (default 100 questions) with the SAME style mix as the whole dataset.

    python scripts\\make_eval_subset.py                 # 100 questions sampled from ALL 2,410 pairs (the model v2 is trained on all of them)
    python scripts\\make_eval_subset.py --pool val     # old behaviour: only the held-out validation chunks of dataset v1

Steps: count the styles in the whole dataset (data/qa_filtered.jsonl) -> give each style its share of N (largest remainder,
so the counts add up to exactly N) -> pick that many questions per style with a fixed seed, spreading them over the source
documents. Writes data/eval_subset/ : qa_eval_<N>.jsonl (for Priya), qa_eval_<N>.csv, manifest_<N>.json (proof of the proportions).
Never overwrites existing files (use --force).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def allocate(counts: Counter, n: int) -> dict:
    """Largest-remainder allocation: share of each style in the whole data, summing to exactly n."""
    total = sum(counts.values())
    exact = {k: n * v / total for k, v in counts.items()}
    alloc = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - alloc[k], reverse=True)[: n - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def pick(rows, k, rng):
    """k rows, random but spread over documents (always take from the least-used document next)."""
    rows = rows[:]
    rng.shuffle(rows)
    used, chosen = Counter(), []
    while rows and len(chosen) < k:
        i = min(range(len(rows)), key=lambda j: used[rows[j]["source_doc"]])
        r = rows.pop(i)
        used[r["source_doc"]] += 1
        chosen.append(r)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool", choices=["val", "all"], default="all",
                    help="val = only chunks the model never saw in training (default); all = whole dataset")
    ap.add_argument("--dataset", default="v2", help="dataset version the model was trained on (for the in_training flag)")
    ap.add_argument("--out", default=str(DATA / "eval_subset"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    qa = read_jsonl(DATA / "qa_filtered.jsonl")
    val_chunks = {r["chunk_id"] for r in read_jsonl(DATA / "datasets" / "v1_val_meta.jsonl")} if a.pool == "val" else set()
    train_chunks = {r["chunk_id"] for r in read_jsonl(DATA / "datasets" / f"{a.dataset}_train_meta.jsonl")}
    for r in qa:
        r["in_training"] = r["chunk_id"] in train_chunks
    pool = [r for r in qa if r["chunk_id"] in val_chunks] if a.pool == "val" else qa

    whole = Counter(r["style"] for r in qa)                      # proportions come from the WHOLE dataset
    # rare style (table, only 6 questions, none in the held-out split): force TABLE_MIN questions, the rest follows the whole-dataset mix
    TABLE_MIN = 2
    rest = Counter({k: v for k, v in whole.items() if k != "table"})
    alloc = allocate(rest, a.n - TABLE_MIN)
    alloc["table"] = TABLE_MIN
    by_style = defaultdict(list)
    for r in pool:
        by_style[r["style"]].append(r)
    if len(by_style["table"]) < TABLE_MIN:           # table questions only exist in training chunks: use them, flagged in_training
        by_style["table"] = [r for r in qa if r["style"] == "table"]
    short = {s: (k, len(by_style[s])) for s, k in alloc.items() if k > len(by_style[s])}
    if short:
        raise SystemExit(f"pool too small for {short} (style: wanted, available). Use --pool all or a smaller --n")

    rng = random.Random(a.seed)
    chosen = []
    for style in sorted(alloc):
        chosen += pick(by_style[style], alloc[style], rng)
    rng.shuffle(chosen)

    items = []
    for i, r in enumerate(chosen, 1):
        items.append({
            "id": f"sub-{i:03d}", "question": r["question"], "history": [],
            "reference_answer": r["answer"], "style": r["style"], "answerable": not r["abstain"],
            "evidence": [{"source_doc": r["source_doc"], "location": r["location"]}],
            "chunk_id": r["chunk_id"], "in_training": r["in_training"],
        })

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f_jsonl, f_csv, f_man = out / f"qa_eval_{a.n}.jsonl", out / f"qa_eval_{a.n}.csv", out / f"manifest_{a.n}.json"
    if not a.force and any(p.exists() for p in (f_jsonl, f_csv, f_man)):
        raise SystemExit(f"{out} already has qa_eval_{a.n}.* - use --force to overwrite")
    f_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    with open(f_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "style", "answerable", "question", "reference_answer", "source_doc", "location", "in_training"])
        for x in items:
            w.writerow([x["id"], x["style"], x["answerable"], x["question"], x["reference_answer"],
                        x["evidence"][0]["source_doc"], x["evidence"][0]["location"], x["in_training"]])

    sub = Counter(x["style"] for x in items)
    table = {s: {"whole_count": whole[s], "whole_pct": round(100 * whole[s] / len(qa), 1),
                 "subset_count": sub.get(s, 0), "subset_pct": round(100 * sub.get(s, 0) / len(items), 1)} for s in sorted(whole)}
    manifest = {"n": len(items), "seed": a.seed, "pool": a.pool, "whole_dataset_size": len(qa), "pool_size": len(pool),
                "method": "stratified by style, largest-remainder allocation, seeded, spread over documents; table fixed at 2 (taken from training chunks, flagged in_training)",
                "styles": table, "documents": dict(Counter(x["evidence"][0]["source_doc"] for x in items)),
                "in_training_count": sum(x["in_training"] for x in items)}
    f_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"{'style':14}{'whole':>8}{'whole %':>9}{'subset':>8}{'subset %':>10}")
    for s, t in table.items():
        print(f"{s:14}{t['whole_count']:>8}{t['whole_pct']:>9}{t['subset_count']:>8}{t['subset_pct']:>10}")
    print(f"\n{len(items)} questions from {len(manifest['documents'])} documents, {manifest['in_training_count']} seen in training")
    print(f"written: {f_jsonl}\n         {f_csv}\n         {f_man}")


if __name__ == "__main__":
    main()
