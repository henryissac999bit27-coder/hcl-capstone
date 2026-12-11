"""Project A - build the training data (Phase 1) and run the baseline (Phase 2).

    python main.py --step describe    image-only PPTX slides -> text via the vision model (run BEFORE chunks)  [--force]
    python main.py --step chunks      read the corpus -> data/chunks.jsonl
    python main.py --step qa          generate QA pairs (resumable)       [--per-doc 5] [--max-chunks N] [--gaps] [--fresh]
    python main.py --step abstain     add 'not in the documents' questions (about 7%)
    python main.py --step filter      dedup + quality filter + leakage check
    python main.py --step coverage    coverage report (pairs per document / chunk, chunks without pairs)
    python main.py --step review      random 10% sample to read by hand -> results/manual_review.csv
    python main.py --step build       chat-format train/val JSONL + stats (split by chunk)
    python main.py --step all         chunks -> qa -> abstain -> filter -> coverage -> review -> build
    python main.py --step train       QLoRA fine-tuning on a GPU (Kaggle/Colab) [--dry-run] [--set training.epochs=2 ...]
    python main.py --step usage       estimated API cost so far (also shown after every step)
    python main.py --step baseline    base SLM on the golden dev set (needs GPU + golden_dev.jsonl)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root -> `common`

import yaml
from dotenv import load_dotenv

from src.qa_generator import BudgetExceeded, configure_budget, usage_summary
from src.utils import apply_overrides, get_logger, load_config, read_jsonl, resolve, write_jsonl

log = get_logger("main")


def P(cfg, key):
    return resolve(cfg, cfg["paths"][key])


def load_chunks(cfg):
    path = P(cfg, "chunks_file")
    if not path.exists():
        sys.exit("data/chunks.jsonl not found - run: python main.py --step chunks")
    return read_jsonl(path)


def step_describe(cfg, args):
    if not cfg.get("vision", {}).get("enabled", True):
        print("vision.enabled is false in config.yaml - nothing to do.")
        return
    from src.vision import describe_corpus
    report = describe_corpus(cfg, P(cfg, "corpus_dir"), P(cfg, "parsed_dir"), P(cfg, "cache_dir"), args.limit_docs, args.force)
    if not report:
        print("No PPTX files in the corpus - nothing to describe.")
    for r in report:
        print(f"{r['doc'][:45]:45} {r['status']}   {r['stats'] or ''}")
    print("\nNext: python main.py --step chunks   (described slides are picked up automatically)")


def step_chunks(cfg, args):
    from src.data_loader import load_chunks_for_corpus
    chunks, report = load_chunks_for_corpus(cfg, args.limit_docs)
    write_jsonl(P(cfg, "chunks_file"), chunks)
    print(f"\n{'document':45} {'source':18} {'elements':>8} {'chunks':>6} {'tables':>6}")
    for r in report:
        print(f"{r['doc'][:45]:45} {str(r['source']):18} {r['elements']:8d} {r['chunks']:6d} {r['tables']:6d}"
              + (f"   ERROR {r['error']}" if r["error"] else ""))
    print(f"\nTotal: {len(chunks)} chunks from {len(report)} documents -> {P(cfg, 'chunks_file')}")


def step_qa(cfg, args):
    from src.qa_generator import run_generation
    n = run_generation(load_chunks(cfg), cfg, P(cfg, "cache_dir"), P(cfg, "qa_raw_file"),
                       args.max_chunks, args.per_doc, args.gaps, args.fresh)
    total = len(read_jsonl(P(cfg, "qa_raw_file")))
    log.info("added %d pairs; %s now holds %d pairs", n, P(cfg, "qa_raw_file").name, total)


def step_abstain(cfg, args):
    from src.qa_generator import abstention_target, run_abstention
    base = P(cfg, "qa_filtered_file")
    n_base = len([r for r in read_jsonl(base if base.exists() else P(cfg, "qa_raw_file")) if not r.get("abstain")])
    if not n_base:
        sys.exit("No QA pairs yet - run --step qa (and preferably --step filter) first.")
    target = abstention_target(n_base, cfg["abstention"]["ratio"])
    log.info("%d regular pairs -> generating about %d abstention questions (%.0f%%)", n_base, target,
             100 * cfg["abstention"]["ratio"])
    n = run_abstention(load_chunks(cfg), cfg, P(cfg, "cache_dir"), P(cfg, "qa_abstain_file"), target)
    log.info("saved %d abstention questions to %s", n, P(cfg, "qa_abstain_file"))


def step_filter(cfg, args):
    from src.qa_filter import filter_pairs, leakage_check, llm_quality_check
    chunks_by_id = {c["chunk_id"]: c for c in load_chunks(cfg)}
    rows = read_jsonl(P(cfg, "qa_raw_file")) + read_jsonl(P(cfg, "qa_abstain_file"))
    if not rows:
        sys.exit("Nothing to filter - run --step qa first.")
    fcfg = cfg["filter"]
    kept, rejected = filter_pairs(rows, chunks_by_id, fcfg)
    if fcfg.get("llm_check"):
        from src.qa_generator import build_api
        kept, rej2 = llm_quality_check(kept, chunks_by_id, build_api(cfg["qa_generation"], P(cfg, "cache_dir")), cfg)
        rejected += rej2
    kept, leaked, checked = leakage_check(kept, P(cfg, "golden_dev"), fcfg.get("leakage_jaccard", 0.8))
    rejected += leaked
    write_jsonl(P(cfg, "qa_filtered_file"), kept)
    write_jsonl(P(cfg, "qa_rejected_file"), rejected)
    from collections import Counter
    print(f"\nkept {len(kept)} of {len(rows)} pairs; removed {len(rejected)}:")
    for reason, n in Counter(r["reject_reason"] for r in rejected).most_common():
        print(f"  {reason:15} {n}")
    if not checked:
        print("\nLEAKAGE CHECK SKIPPED: golden/golden_dev.jsonl does not exist yet. Re-run --step filter once Priya shares it.")
    else:
        print(f"\nleakage check against golden_dev: {len(leaked)} pairs removed")


def step_coverage(cfg, args):
    from src.qa_filter import coverage_markdown, coverage_report
    from src.qa_generator import usable_chunks
    chunks = load_chunks(cfg)
    f = P(cfg, "qa_filtered_file")
    pairs = read_jsonl(f) if f.exists() else read_jsonl(P(cfg, "qa_raw_file")) + read_jsonl(P(cfg, "qa_abstain_file"))
    usable = {c["chunk_id"] for c in usable_chunks(chunks, cfg["qa_generation"])}
    rep = coverage_report(chunks, pairs, usable, cfg["qa_generation"].get("target_total_pairs", []))
    out = resolve(cfg, cfg["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "coverage_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "coverage_report.md").write_text(coverage_markdown(rep), encoding="utf-8")
    print(coverage_markdown(rep).split("## Chunks without")[0])
    print(f"Chunks without pairs: {len(rep['chunks_without_pairs'])}  (list in results/coverage_report.md; "
          f"fill with: python main.py --step qa --gaps)")


def step_review(cfg, args):
    from src.qa_filter import write_review_sample
    f = P(cfg, "qa_filtered_file")
    if not f.exists():
        sys.exit("Run --step filter first.")
    chunks_by_id = {c["chunk_id"]: c for c in load_chunks(cfg)}
    out = resolve(cfg, cfg["paths"]["results_dir"]) / "manual_review.csv"
    n = write_review_sample(read_jsonl(f), chunks_by_id, out, cfg["review"]["fraction"], cfg["review"]["seed"])
    print(f"{n} random pairs written to {out}\nRead them in Excel, fill 'verdict' and 'error_type', "
          f"then write the most common errors of the generating LLM in your notes (the guide asks for this).")


def step_build(cfg, args):
    from src.dataset_builder import build_dataset
    f = P(cfg, "qa_filtered_file")
    if not f.exists():
        sys.exit("Run --step filter first.")
    system_prompt = yaml.safe_load(P(cfg, "slm_config").read_text(encoding="utf-8"))["system_prompt"]
    rows = read_jsonl(f)
    stats = build_dataset(rows, system_prompt, cfg["dataset"], P(cfg, "dataset_dir"),
                          {"qa_provider": cfg["qa_generation"]["provider"]})
    lo, hi = (cfg["qa_generation"].get("target_total_pairs", [0, 0]) + [0, 0])[:2]
    print(json.dumps({k: stats[k] for k in ("version", "split_by", "total", "train", "val", "abstention_share_pct")}, indent=2))
    print(f"files in {P(cfg, 'dataset_dir')}  (target range {lo}-{hi}: "
          f"{'inside' if lo <= stats['total']['pairs'] <= hi else 'OUTSIDE'})")


def step_train(cfg, args):
    from src.train import train
    train(cfg, dry_run=args.dry_run)


def step_usage(cfg, args):
    print(usage_summary())
    print("This is an ESTIMATE from token counts. The real balance is in the Azure portal (Cost Management + Billing).")


def step_all(cfg, args):
    for fn in (step_describe, step_chunks, step_qa, step_filter, step_abstain, step_filter, step_coverage, step_review, step_build):
        fn(cfg, args)


def step_baseline(cfg, args):
    from src.inference import Answerer
    dev = read_jsonl(P(cfg, "golden_dev"))
    if not dev:
        sys.exit("golden_dev.jsonl not found yet (Priya releases it ~week 4).")
    bot = Answerer()
    rows = [{"id": q["id"], **bot.answer(q["question"], q.get("history") or [])} for q in dev]
    out = resolve(cfg, cfg["paths"]["results_dir"]) / "baseline_dev.jsonl"
    write_jsonl(out, rows)
    log.info("saved %d answers to %s", len(rows), out)


STEPS = {"describe": step_describe, "chunks": step_chunks, "qa": step_qa, "abstain": step_abstain, "filter": step_filter,
         "train": step_train, "usage": step_usage, "coverage": step_coverage, "review": step_review, "build": step_build, "all": step_all,
         "baseline": step_baseline}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--step", required=True, choices=list(STEPS))
    ap.add_argument("--limit-docs", type=int, default=None, help="chunks step: only the first N documents")
    ap.add_argument("--max-chunks", type=int, default=None, help="qa step: stop after N chunks (test runs)")
    ap.add_argument("--per-doc", type=int, default=None, help="qa step: N evenly spaced chunks from EACH document")
    ap.add_argument("--gaps", action="store_true", help="qa step: retry only chunks without pairs (higher temperature)")
    ap.add_argument("--dry-run", action="store_true", help="train step: 20 steps only, saves nothing (memory/speed check)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value, e.g. training.epochs=2")
    ap.add_argument("--force", action="store_true", help="describe step: redo decks that were already described")
    ap.add_argument("--fresh", action="store_true", help="qa step: delete qa_raw.jsonl and start over")
    args = ap.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    cfg = apply_overrides(load_config(args.config), args.set)
    configure_budget(cfg)
    try:
        STEPS[args.step](cfg, args)
    except BudgetExceeded as e:
        sys.exit(f"\n{e}\n{usage_summary()}")
    if args.step in ("describe", "qa", "abstain", "filter", "all"):
        print("\n" + usage_summary())
