"""Quality control: dedup + quality filter + leakage check, coverage report, manual-review sample.

Every removed pair is kept in qa_rejected.jsonl with a `reject_reason`, so nothing disappears silently.
"""
from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .utils import get_logger, read_jsonl

log = get_logger("qa_filter")

_BAD_Q = re.compile(r"\b(the passage|the text|this (paper|study|work|article|document|section)|"
                    r"the same (work|paper|study|article)|the (described|discussed|presented|above|given) |"
                    r"(in|of|by|from) the (paper|study|work|article)\b|according to the (passage|text|authors))", re.I)
_HYPHENS = {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2212": "-", "\u00a0": " "}
_STOP = {"because", "the", "a", "an", "is", "are", "it", "they", "of", "to", "and", "as", "by", "in", "on", "for",
         "that", "this", "with", "was", "were", "be", "or", "its", "their", "from", "at"}


def norm(t: str) -> str:
    for k, v in _HYPHENS.items():
        t = t.replace(k, v)
    return " ".join(t.split())


def tok(t: str) -> set:
    return set(re.findall(r"[a-z0-9]+", t.lower()))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 0.0


def _support(answer: str, chunk_text: str) -> float:
    a = tok(answer) - _STOP
    return 1.0 if not a else len(a & tok(chunk_text)) / len(a)


# ------------------------------------------------------------------------------ the filter
def _is_duplicate(qt, at, cid, seen, near_dup):
    """Compare questions AND answers: similar wording with a different answer is a different fact."""
    for q2, a2, c2 in seen:
        qj, aj = jaccard(qt, q2), jaccard(at, a2)
        contained = len(at & a2) / max(1, min(len(at), len(a2)))     # one answer inside the other
        if c2 == cid:      # same chunk: paraphrases of one fact
            if qj >= 0.9 or (qj >= 0.6 and aj >= 0.4) or (aj >= 0.7 and qj >= 0.3) or (contained >= 0.8 and qj >= 0.45):
                return True
        elif qj >= near_dup and aj >= 0.5:   # other chunk, same document
            return True
    return False


def filter_pairs(rows: list, chunks_by_id: dict, fcfg: dict):
    """Returns (kept, rejected). Order of checks: format, bad phrases, circular, unsupported, duplicates."""
    kept, rejected = [], []
    seen_by_doc = defaultdict(list)
    for r in rows:
        q, a = norm(r["question"]), norm(r["answer"])
        r = {**r, "question": q, "answer": a}
        reason = None
        if not q or not a or len(a) > fcfg.get("max_answer_chars", 600) or len(q) < 10:
            reason = "format"
        elif _BAD_Q.search(q):
            reason = "bad_phrase"
        elif not r.get("abstain"):
            at_core = tok(a) - _STOP
            if len(at_core) >= 3 and len(at_core & tok(q)) / len(at_core) >= 0.7:
                reason = "circular"
            elif _support(a, chunks_by_id[r["chunk_id"]]["text"]) < fcfg.get("min_answer_overlap", 0.5):
                reason = "unsupported"
        if reason is None:
            qt, at = tok(q), tok(a)
            if _is_duplicate(qt, at, r["chunk_id"], seen_by_doc[r["source_doc"]], fcfg.get("near_dup_jaccard", 0.8)):
                reason = "duplicate"
            else:
                seen_by_doc[r["source_doc"]].append((qt, at, r["chunk_id"]))
        (rejected.append({**r, "reject_reason": reason}) if reason else kept.append(r))
    return kept, rejected


def llm_quality_check(rows: list, chunks_by_id: dict, api, cfg: dict):
    """LLM judge (filter.llm_check: true): per chunk ONE call judges every pair as supported / standalone / useful.
    Unclear or missing verdicts keep the pair. Returns (kept, rejected)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .qa_generator import parse_json_list, render
    by_chunk = defaultdict(list)
    for r in rows:
        by_chunk[r["chunk_id"]].append(r)
    kept, rejected = [], []

    def judge(cid, items):
        regular = [r for r in items if not r.get("abstain")]
        out = [(r, None) for r in items if r.get("abstain")]
        if not regular:
            return out
        pairs = "\n".join(f"{i + 1}. Q: {r['question']}\n   A: {r['answer']}" for i, r in enumerate(regular))
        raw = api.chat([{"role": "user", "content": render(cfg["prompts"]["quality_check_user"],
                                                           passage=chunks_by_id[cid]["text"], pairs=pairs)}],
                       0.0, cfg["qa_generation"]["max_tokens"])
        verdicts = parse_json_list(raw)
        for i, r in enumerate(regular):
            v = verdicts[i] if i < len(verdicts) else {}
            if v is False:                                   # old style: plain true/false list = supported?
                v = {"supported": False}
            v = v if isinstance(v, dict) else {}
            reason = ("llm_unsupported" if v.get("supported") is False else
                      "llm_not_standalone" if v.get("standalone") is False else
                      "llm_low_value" if v.get("useful") is False else None)
            out.append((r, reason))
        return out

    workers = max(1, int(cfg["qa_generation"].get("concurrency", 1)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(judge, cid, items): cid for cid, items in by_chunk.items()}
        try:
            for n, fut in enumerate(as_completed(futures), start=1):
                try:
                    results = fut.result()
                except RuntimeError as e:
                    if str(e).startswith("HTTP"):
                        raise
                    log.warning("judge skipped chunk %s (pairs kept): %s", futures[fut], e)
                    results = [(r, None) for r in by_chunk[futures[fut]]]
                for r, reason in results:
                    (rejected.append({**r, "reject_reason": reason}) if reason else kept.append(r))
                if n % 50 == 0 or n == len(futures):
                    log.info("quality judge: %d/%d chunks checked", n, len(futures))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return kept, rejected


llm_support_check = llm_quality_check      # old name


def leakage_check(rows: list, golden_path, jaccard_thr: float = 0.8):
    """Remove pairs that match a golden question (exact or near-duplicate). Returns (clean, leaked, checked).
    `checked` is False when no golden file exists yet - then nothing can be removed."""
    p = Path(golden_path)
    golden = read_jsonl(p) if p.exists() else []
    if not golden:
        return rows, [], False
    gq = [tok(norm(g["question"])) for g in golden]
    clean, leaked = [], []
    for r in rows:
        t = tok(r["question"])
        (leaked.append({**r, "reject_reason": "leakage"}) if any(jaccard(t, g) >= jaccard_thr for g in gq)
         else clean.append(r))
    return clean, leaked, True


# ---------------------------------------------------------------------------- coverage report
def coverage_report(chunks: list, pairs: list, usable_ids: set, target: list) -> dict:
    per_chunk = Counter(r["chunk_id"] for r in pairs if not r.get("abstain"))
    per_doc = Counter(r["source_doc"] for r in pairs)
    styles = Counter(r["style"] for r in pairs)
    chunks_doc = Counter(c["source_doc"] for c in chunks if c["chunk_id"] in usable_ids)
    covered_doc = Counter(c["source_doc"] for c in chunks if c["chunk_id"] in usable_ids and per_chunk[c["chunk_id"]])
    missing = [{"chunk_id": c["chunk_id"], "source_doc": c["source_doc"], "location": c["location"],
                "type": c["type"], "preview": c["text"][:90].replace("\n", " ")}
               for c in chunks if c["chunk_id"] in usable_ids and not per_chunk[c["chunk_id"]]]
    n = len(pairs)
    return {"total_pairs": n, "abstention_pairs": sum(1 for r in pairs if r.get("abstain")),
            "usable_chunks": len(usable_ids), "chunks_with_pairs": len(usable_ids) - len(missing),
            "coverage_pct": round(100 * (len(usable_ids) - len(missing)) / max(len(usable_ids), 1), 1),
            "target_range": target, "in_target_range": bool(target and target[0] <= n <= target[1]),
            "per_document": [{"doc": d, "pairs": per_doc.get(d, 0), "usable_chunks": chunks_doc[d],
                              "chunks_covered": covered_doc[d]} for d in sorted(chunks_doc)],
            "styles": dict(styles), "chunks_without_pairs": missing}


def coverage_markdown(rep: dict) -> str:
    lo, hi = (rep["target_range"] + [None, None])[:2]
    lines = ["# Coverage report", "",
             f"- Pairs: **{rep['total_pairs']}** (abstention: {rep['abstention_pairs']}) - target range {lo}-{hi}: "
             f"**{'inside' if rep['in_target_range'] else 'OUTSIDE'}**",
             f"- Usable chunks with at least one pair: {rep['chunks_with_pairs']}/{rep['usable_chunks']} "
             f"({rep['coverage_pct']}%)", "", "## Per document", "",
             "| document | pairs | usable chunks | chunks covered |", "|---|---:|---:|---:|"]
    lines += [f"| {d['doc']} | {d['pairs']} | {d['usable_chunks']} | {d['chunks_covered']} |" for d in rep["per_document"]]
    lines += ["", "## Styles", ""] + [f"- {k}: {v}" for k, v in sorted(rep["styles"].items())]
    lines += ["", f"## Chunks without any pair ({len(rep['chunks_without_pairs'])}) - run `--step qa --gaps` to fill", ""]
    lines += [f"- `{m['chunk_id']}` ({m['location']}, {m['type']}): {m['preview']}"
              for m in rep["chunks_without_pairs"][:200]]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------ manual review sample
def write_review_sample(pairs: list, chunks_by_id: dict, out_csv, fraction: float = 0.10, seed: int = 42) -> int:
    """Random 10% for you to read. Fill `verdict` (ok/bad) and `error_type`; the most common errors go in your notes."""
    rnd = random.Random(seed)
    k = max(1, int(len(pairs) * fraction))
    sample = rnd.sample(pairs, min(k, len(pairs)))
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["chunk_id", "source_doc", "location", "style", "abstain", "question", "answer",
                    "chunk_text", "verdict (ok/bad)", "error_type", "notes"])
        for r in sample:
            w.writerow([r["chunk_id"], r["source_doc"], r["location"], r["style"], r.get("abstain", False),
                        r["question"], r["answer"], chunks_by_id[r["chunk_id"]]["text"][:1500], "", "", ""])
    return len(sample)
