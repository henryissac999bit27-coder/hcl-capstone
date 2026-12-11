"""Quick closed-book check of a model on the dataset's own questions (no documents are shown to the model).

    python scripts/quick_check.py --adapter adapters/ft_r16_e3_v1 --n 40     # fine-tuned model
    python scripts/quick_check.py --n 40                                      # base model (no adapter)

It asks the model N answerable questions from the TRAINING set (seen during training) and N from the VALIDATION set
(chunks never seen) plus some unanswerable ones, and reports a rough token-overlap F1 against the reference answers,
how often the model wrongly refuses, and how often it correctly says "I could not find this in the documents".
This is a rough indicator only - READ the saved answers. The real comparison runs on the golden dev set.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from src.utils import read_jsonl  # noqa: E402


def words(t: str) -> list:
    return re.findall(r"[a-z0-9]+", t.lower())


def f1(answer: str, reference: str) -> float:
    a, r = words(answer), words(reference)
    if not a or not r:
        return 0.0
    common = 0
    pool = list(r)
    for w in a:
        if w in pool:
            pool.remove(w)
            common += 1
    if common == 0:
        return 0.0
    p, rec = common / len(a), common / len(r)
    return 2 * p * rec / (p + rec)


def is_refusal(t: str) -> bool:
    return "could not find" in t.lower() or "couldn't find" in t.lower()


def pick(rows: list, n: int, n_abstain: int, seed: int = 42) -> list:
    rnd = random.Random(seed)
    ref_abs = [r for r in rows if is_refusal(r["messages"][-1]["content"])]
    reg = [r for r in rows if not is_refusal(r["messages"][-1]["content"])]
    return rnd.sample(reg, min(n, len(reg))) + rnd.sample(ref_abs, min(n_abstain, len(ref_abs)))


def summarize(results: list) -> dict:
    reg = [x for x in results if not x["ref_refusal"]]
    ab = [x for x in results if x["ref_refusal"]]
    pct = lambda k, xs: round(100 * sum(1 for x in xs if k(x)) / len(xs), 1) if xs else None
    return {"answerable_questions": len(reg), "mean_f1": round(sum(x["f1"] for x in reg) / len(reg), 3) if reg else None,
            "wrongly_refused_%": pct(lambda x: x["refused"], reg),
            "unanswerable_questions": len(ab), "correctly_refused_%": pct(lambda x: x["refused"], ab),
            "avg_answer_words": round(sum(len(words(x["answer"])) for x in results) / max(len(results), 1), 1)}


def run(llm, rows: list) -> list:
    out = []
    for r in rows:
        ref = r["messages"][-1]["content"]
        ans = llm.generate(r["messages"][:-1], max_new_tokens=80)["text"]
        out.append({"question": r["messages"][-2]["content"], "reference": ref, "answer": ans,
                    "f1": f1(ans, ref), "ref_refusal": is_refusal(ref), "refused": is_refusal(ans)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="adapter folder; omit for the base model")
    ap.add_argument("--n", type=int, default=40, help="answerable questions per split")
    ap.add_argument("--abstain", type=int, default=10, help="unanswerable questions per split")
    ap.add_argument("--data-dir", default="data/datasets")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from common.llm_client import SLMClient
    llm = SLMClient(adapter_path=a.adapter)
    name = Path(a.adapter).name if a.adapter else "base"
    report = {"model": name}
    for split in ("train", "val"):
        rows = read_jsonl(Path(a.data_dir) / f"{a.version}_{split}.jsonl")
        res = run(llm, pick(rows, a.n, a.abstain))
        report[split] = {"summary": summarize(res), "answers": res}
        label = "SEEN in training" if split == "train" else "UNSEEN (validation chunks)"
        print(f"\n=== {name} | {label} ===\n{json.dumps(report[split]['summary'], indent=1)}")
        for x in res[:4]:
            print(f"  Q: {x['question']}\n     reference: {x['reference']}\n     answer   : {x['answer']}")
    out = Path(a.out or f"results/quick_check_{name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nsaved", out)
