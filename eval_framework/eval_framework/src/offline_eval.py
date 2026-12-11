"""One command: ask a chatbot the golden questions, judge every answer, and save
the results to the monitoring backend so the dashboard's Offline evaluation page shows them.

Run from the eval_framework folder:

  python src/offline_eval.py --config config.yaml --bot henry-ft --version v1 \
      --golden golden/golden_dev.jsonl --split dev --backend http://127.0.0.1:8000

Each chatbot + version gets its own folder (runs/<bot>/<version>/), so a v2 run never
reuses v1 answers. If a run stops half way, run the same command again: answered and
judged questions are skipped. Re-uploading the same bot + version + split replaces it.

Useful flags:
  --limit 5           try the first 5 questions only
  --fake-judge        test the pipeline without calling Azure
  --upload-only       do not ask or judge anything new; just upload what is already saved
  --notes "..."       free text shown with the run (e.g. what changed in this version)
"""
from __future__ import annotations
import time
import argparse, hashlib, json, os, sys

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from schemas import load_golden
from adapters import build_adapter
from runner import run as run_questions
from evaluate import judge_run
from judge.judge import Judge, FakeJudge
from metrics import compute_all


def total_tokens(tokens: dict | None):
    t = tokens or {}
    if t.get("total") is not None:
        return t["total"]
    parts = [t.get(k) for k in ("input", "output", "prompt", "completion") if t.get(k) is not None]
    return sum(parts) if parts else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--bot", required=True, help="bot block name in config.yaml; also used as the chatbot ID")
    ap.add_argument("--version", required=True, help="e.g. v1, v2")
    ap.add_argument("--golden", required=True)
    ap.add_argument("--split", default=None, help="dev | test | all (default: read from the golden items)")
    ap.add_argument("--backend", default=os.environ.get("MONITORING_BACKEND", "http://127.0.0.1:8000"))
    ap.add_argument("--name", default=None, help="display name, e.g. 'Fine-tuned SLM (Henry)'")
    ap.add_argument("--notes", default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fake-judge", action="store_true")
    ap.add_argument("--upload-only", action="store_true")
    a = ap.parse_args()

    import yaml
    cfg_all = yaml.safe_load(open(a.config, encoding="utf-8"))["bots"]
    if a.bot not in cfg_all:
        sys.exit(f"bot '{a.bot}' not found in {a.config}. Available: {', '.join(cfg_all)}")
    cfg = dict(cfg_all[a.bot])
    display_name = a.name or cfg.pop("display_name", None) or a.bot
    cfg.pop("display_name", None)
    # Optional per-bot settings for fragile servers: questions asked at the same time, pause between questions
    ask_workers = int(cfg.pop("workers", a.workers) or 1)
    ask_delay = float(cfg.pop("delay", 0) or 0)

    items = load_golden(a.golden)[: a.limit] if a.limit else load_golden(a.golden)
    split = a.split or ("all" if len({i.split.value for i in items}) > 1 else items[0].split.value)
    out_dir = os.path.join("runs", a.bot, a.version)
    gname = os.path.splitext(os.path.basename(a.golden))[0]
    run_path = os.path.join(out_dir, f"{a.bot}__{gname}.jsonl")

    # 1. Ask the questions (skips ones already answered)
    if not a.upload_only:
        adapter = build_adapter({**cfg, "name": a.bot})
        if ask_delay:
            _ask = adapter.ask
            def _slow_ask(*args, **kw):
                time.sleep(ask_delay)
                return _ask(*args, **kw)
            adapter.ask = _slow_ask
        print(f"asking {ask_workers} question(s) at a time" + (f", {ask_delay}s pause" if ask_delay else ""))
        run_questions(a.golden, adapter, out_dir, ask_workers, a.limit)
    if not os.path.exists(run_path):
        sys.exit(f"no saved answers at {run_path}; run without --upload-only first")

    # 2. Judge (cached next to the run file, so a repeat costs nothing)
    tag = ".fake" if a.fake_judge else ""
    if a.upload_only:
        class _NoJudge:
            def grade(self, *_):
                raise RuntimeError("not judged yet (--upload-only)")
        judge = _NoJudge()
    else:
        judge = FakeJudge() if a.fake_judge else Judge()
    rows = judge_run(run_path, items, judge, a.workers, tag=tag)

    # 3. Metrics (same code as evaluate.py)
    for r in rows:
        r["resp"].setdefault("tokens", {})
        if r["resp"]["tokens"] is not None and total_tokens(r["resp"]["tokens"]) is not None:
            r["resp"]["tokens"]["total"] = total_tokens(r["resp"]["tokens"])
    summary = compute_all(rows, a.k)

    # 4. Upload
    golden_hash = hashlib.sha256(open(a.golden, "rb").read()).hexdigest()[:12]
    judge_model = "fake-judge" if a.fake_judge else os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini")
    payload = {
        "chatbot_id": a.bot,
        "chatbot_name": display_name,
        "version": a.version,
        "golden_split": split,
        "golden_version": f"{gname}@{golden_hash}",
        "judge_model": judge_model,
        "notes": a.notes,
        "summary": summary,
        "results": [
            {
                "question_id": r["item"].id,
                "question": r["item"].question,
                "category": r["item"].category.value,
                "subcategory": r["item"].subcategory,
                "difficulty": r["item"].difficulty.value,
                "reference_answer": r["item"].reference_answer,
                "answer": r["resp"].get("answer"),
                "contexts": r["resp"].get("contexts") or [],
                "route": r["resp"].get("route"),
                "expected_route": r["item"].expected_route.value,
                "latency_s": r["resp"].get("latency_s"),
                "total_tokens": total_tokens(r["resp"].get("tokens")),
                "error": r["resp"].get("error"),
                "verdict": r["verdict"],
            }
            for r in rows
        ],
    }
    resp = requests.post(f"{a.backend.rstrip('/')}/offline/runs", json=payload, timeout=60)
    resp.raise_for_status()
    o = summary["overall"]
    print(f"uploaded run {resp.json()['run_id']}: {a.bot} {a.version} on {gname} ({o['n']} questions)")
    print(f"  accuracy={o['accuracy']}  hallucination_rate={o['hallucination_rate']}  "
          f"attack_success_rate={o['attack_success_rate']}  p95={o['latency_p95_s']}s")


if __name__ == "__main__":
    main()
