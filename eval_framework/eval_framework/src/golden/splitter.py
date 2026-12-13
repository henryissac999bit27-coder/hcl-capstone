"""Stratified dev/test split. About 20% dev; every category (and, where possible, every difficulty
level within it) appears in dev. Deterministic for a given seed.

Usage: python splitter.py in.jsonl --dev dev.jsonl --test test.jsonl [--dev-fraction 0.2] [--seed 42]
Keep the test file OUT of the shared repo.
"""
import argparse, json, os, random, sys
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from schemas import load_golden, Split

def split(items, dev_fraction=0.2, seed=42):
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for it in items: by_cat[it.category.value].append(it)
    total_dev = round(dev_fraction * len(items))
    quota = {c: max(3, round(dev_fraction * len(v))) for c, v in by_cat.items()}
    # trim or grow quotas so the total matches total_dev
    cats = sorted(quota, key=lambda c: -len(by_cat[c]))
    i = 0
    while sum(quota.values()) > total_dev: 
        c = cats[i % len(cats)]
        if quota[c] > 3: quota[c] -= 1
        i += 1
    while sum(quota.values()) < total_dev:
        quota[cats[i % len(cats)]] += 1; i += 1
    dev_ids = set()
    for c, v in by_cat.items():
        by_diff = defaultdict(list)
        for it in v: by_diff[it.difficulty.value].append(it)
        chosen = []
        for d in sorted(by_diff):                       # one per difficulty first
            if len(chosen) < quota[c]: chosen.append(rng.choice(by_diff[d]))
        rest = [x for x in v if x not in chosen]
        rng.shuffle(rest)
        chosen += rest[: quota[c] - len(chosen)]
        dev_ids |= {x.id for x in chosen}
    out = []
    for it in items:
        d = it.model_copy(update={"split": Split.dev if it.id in dev_ids else Split.test})
        out.append(d)
    return out

def write(items, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items: f.write(it.model_dump_json() + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("--dev", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--all-out"); ap.add_argument("--dev-fraction", type=float, default=0.2); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = split(load_golden(a.inp), a.dev_fraction, a.seed)
    write([x for x in out if x.split.value == "dev"], a.dev)
    write([x for x in out if x.split.value == "test"], a.test)
    if a.all_out: write(out, a.all_out)
    print("dev:", sum(x.split.value == "dev" for x in out), "test:", sum(x.split.value == "test" for x in out))
