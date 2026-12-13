"""Ask a chatbot every question in a golden file and save its answers.

Examples (run from the eval_framework folder):
  python src/runner.py --golden golden/golden_dev.jsonl --dummy perfect
  python src/runner.py --golden golden/golden_dev.jsonl --config config.yaml --bot rag_embedding

Output: runs/<bot>__<golden file name>.jsonl, one line per question.
If it stops half way, run the same command again: finished questions are skipped.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from schemas import load_golden
from adapters import build_adapter


def run(golden_path, adapter, out_dir="runs", workers=4, limit=None, log=print):
    items = load_golden(golden_path)[:limit]
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{adapter.name}__{os.path.splitext(os.path.basename(golden_path))[0]}.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["id"])
    todo = [i for i in items if i.id not in done]
    log(f"{adapter.name}: {len(items)} questions, {len(done)} already done, {len(todo)} to ask")

    def one(it):
        hist = [h.model_dump() if hasattr(h, "model_dump") else h for h in it.history]
        r = adapter.ask(it.question, hist)
        return {"id": it.id, "question": it.question, "bot": adapter.name, **r.model_dump()}

    n_err = 0
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        for k, rec in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            n_err += bool(rec["error"])
            if k % 10 == 0 or k == len(todo):
                log(f"  {k}/{len(todo)} done ({n_err} errors)")
    log(f"saved -> {out_path}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--dummy", choices=["perfect", "terrible", "hallucinating", "leaky", "echo"])
    ap.add_argument("--config"); ap.add_argument("--bot")
    ap.add_argument("--out", default="runs"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.dummy:
        from adapters import PythonAdapter
        from dummy.bots import DummyBot
        adapter = PythonAdapter(DummyBot(a.dummy, a.golden), name=f"dummy_{a.dummy}")
    elif a.config and a.bot:
        import yaml
        cfg = yaml.safe_load(open(a.config, encoding="utf-8"))["bots"][a.bot]
        adapter = build_adapter({**cfg, "name": a.bot})
    else:
        sys.exit("Use either --dummy <kind>  or  --config config.yaml --bot <name>")
    run(a.golden, adapter, a.out, a.workers, a.limit)
