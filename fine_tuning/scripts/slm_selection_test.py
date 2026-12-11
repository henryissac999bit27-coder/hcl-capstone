"""Quick SLM selection test (DECISIONS #1). Run on a Colab/Kaggle GPU.

    python scripts/slm_selection_test.py --models meta-llama/Llama-3.2-3B-Instruct Qwen/Qwen2.5-3B-Instruct google/gemma-4-E4B-it --precision 4bit

Same 10 prompts for every model: 5 factual questions answered from a pasted paragraph and 5 routing prompts that must
return JSON. Reports keyword correctness (READ the raw outputs too), valid JSON, route accuracy, tokens/second.
"""
import argparse
import gc
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.llm_client import SLMClient  # noqa: E402

PARAGRAPH = (
    "Lumen-Net is a document classifier released in 2021 by the fictional Brightfield Lab. It has 84 million "
    "parameters and was trained for 12 epochs on 2.4 million labelled pages. On the public DocSet benchmark it "
    "reaches an F1 score of 91.3, compared with 88.7 for the previous best system. Inference takes 35 "
    "milliseconds per page on a single T4 GPU. The authors note that accuracy drops on handwritten pages, "
    "where F1 falls to 74.0.")
FACTUAL = [("How many parameters does Lumen-Net have?", "84"), ("Which benchmark was used to evaluate it?", "docset"),
           ("By how many F1 points does Lumen-Net beat the previous best system?", "2.6"),
           ("How long does inference take per page?", "35"), ("What is the F1 score on handwritten pages?", "74")]
ROUTER_SYSTEM = (
    "You are a router for a document chatbot. Choose ONE route for the latest user message:\n"
    "- small_talk: greetings, thanks, goodbyes\n- retrieve: needs facts from the documents\n"
    "- direct_answer: can be answered from the conversation history alone\n"
    'Reply ONLY with JSON like {"route": "retrieve", "reason": "..."}.')
HIST = [{"role": "user", "content": "What is the warranty period?"},
        {"role": "assistant", "content": "The warranty period is 24 months from the date of purchase."}]
ROUTING = [([], "Hi there!", "small_talk"), ([], "What BLEU score does the base model reach in the paper?", "retrieve"),
           (HIST, "Summarise your last answer in a few words.", "direct_answer"), ([], "Thanks, bye!", "small_talk"),
           ([], "Which table lists the training cost of each model?", "retrieve")]


def extract_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def run_model(name, precision):
    llm = SLMClient(model_name=name, precision=precision)
    res = {"model": name, "precision": precision, "factual": [], "routing": []}
    toks, secs = 0, 0.0
    for q, kw in FACTUAL:
        out = llm.generate([{"role": "user", "content": f"Answer using only this paragraph.\n\n{PARAGRAPH}\n\nQuestion: {q}"}],
                           use_default_system=False, max_new_tokens=100)
        toks += out["output_tokens"]; secs += out["latency_s"]
        res["factual"].append({"q": q, "answer": out["text"], "keyword_ok": kw in out["text"].lower()})
    for hist, msg, expected in ROUTING:
        out = llm.generate([{"role": "system", "content": ROUTER_SYSTEM}] + hist + [{"role": "user", "content": msg}],
                           use_default_system=False, max_new_tokens=80)
        toks += out["output_tokens"]; secs += out["latency_s"]
        js = extract_json(out["text"])
        res["routing"].append({"msg": msg, "raw": out["text"], "valid_json": js is not None,
                               "route_ok": bool(js) and js.get("route") == expected})
    res["summary"] = {"factual_keyword_ok": f"{sum(x['keyword_ok'] for x in res['factual'])}/5",
                      "valid_json": f"{sum(x['valid_json'] for x in res['routing'])}/5",
                      "route_correct": f"{sum(x['route_ok'] for x in res['routing'])}/5",
                      "tokens_per_sec": round(toks / secs, 1) if secs else None}
    del llm
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--precision", default="4bit", choices=["4bit", "fp16", "bf16"])
    ap.add_argument("--out", default="results/slm_selection.json")
    a = ap.parse_args()
    results = [run_model(m, a.precision) for m in a.models]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{'model':45} {'facts':>6} {'json':>6} {'route':>6} {'tok/s':>7}")
    for r in results:
        s = r["summary"]
        print(f"{r['model']:45} {s['factual_keyword_ok']:>6} {s['valid_json']:>6} {s['route_correct']:>6} {s['tokens_per_sec']:>7}")
    print(f"\nRaw outputs saved to {a.out} - read them before deciding, then write the choice in DECISIONS.md")
