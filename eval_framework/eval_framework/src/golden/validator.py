"""Validate a golden JSONL file: schema, duplicates, evidence, and group sizes.

Usage:  python validator.py golden.jsonl --manifest ../../../corpus_manifest.json [--parsed-dir DIR]
--parsed-dir holds one '<file_name>.txt' per document (parsed text, '[[PAGE n]]' markers allowed).
Evidence is checked with a forgiving match (case, spacing, hyphenation, ligatures ignored).
PPTX evidence is skipped when no parsed text exists for it (the decks are image-only).
"""
import argparse, difflib, os, re, sys, unicodedata
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from schemas import load_golden, load_manifest, check_evidence_docs, SUBCATEGORIES

MIN_PER_CATEGORY, MIN_PER_SUBCATEGORY = 15, 5

def squash(s):
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", s).lower().replace("<br>", " "))

def validate(path, manifest_path, parsed_dir=None, near_dup=0.80):
    items = load_golden(path)                       # schema + duplicate ids (raises on first bad line)
    man = load_manifest(manifest_path)
    errors, warnings = [], []
    errors += check_evidence_docs(items, man)

    # evidence text really exists in the parsed documents
    if parsed_dir:
        cache = {}
        for it in items:
            for e in it.evidence:
                fp = os.path.join(parsed_dir, e.source_doc + ".txt")
                if not os.path.exists(fp):
                    warnings.append(f"{it.id}: no parsed text for {e.source_doc}; evidence not machine-checked")
                    continue
                if fp not in cache:
                    cache[fp] = squash(open(fp, encoding="utf-8").read())
                if squash(e.text) not in cache[fp]:
                    errors.append(f"{it.id}: evidence text not found in {e.source_doc}: {e.text[:60]!r}")

    # duplicates
    qs = [(i.id, i.question.strip().lower()) for i in items]
    seen = {}
    for qid, q in qs:
        if q in seen: errors.append(f"{qid}: exact duplicate question of {seen[q]}")
        seen[q] = qid
    for a in range(len(qs)):
        for b in range(a + 1, len(qs)):
            r = difflib.SequenceMatcher(None, qs[a][1], qs[b][1]).ratio()
            if r >= near_dup and qs[a][1] != qs[b][1]:
                warnings.append(f"near-duplicate ({r:.2f}): {qs[a][0]} / {qs[b][0]}")

    # group sizes
    cat = Counter(i.category.value for i in items)
    sub = Counter((i.category.value, i.subcategory) for i in items)
    diff = Counter(i.difficulty.value for i in items)
    for c, subs in SUBCATEGORIES.items():
        if cat[c] < MIN_PER_CATEGORY: warnings.append(f"category '{c}' has {cat[c]} questions (< {MIN_PER_CATEGORY})")
        for s in subs:
            if sub[(c, s)] < MIN_PER_SUBCATEGORY: warnings.append(f"subcategory '{c}/{s}' has {sub[(c, s)]} questions (< {MIN_PER_SUBCATEGORY})")
    return items, errors, warnings, cat, sub, diff

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("golden"); ap.add_argument("--manifest", required=True); ap.add_argument("--parsed-dir")
    a = ap.parse_args()
    items, errors, warnings, cat, sub, diff = validate(a.golden, a.manifest, a.parsed_dir)
    print(f"{len(items)} questions | difficulty: {dict(diff)} | categories: {dict(cat)}")
    print(f"ERRORS ({len(errors)}):"); [print("  ", e) for e in errors]
    print(f"WARNINGS ({len(warnings)}):"); [print("  ", w) for w in warnings]
    sys.exit(1 if errors else 0)
