"""Why is an answer slow?  Measures tokens per second and checks where the model really sits (GPU / CPU).

Run from fine_tuning (the server must be STOPPED, the GPU holds only one copy):
    set SLM_FORCE_GPU0=1
    python scripts\bench_latency.py --adapter adapters\ft_r16_e6_final_v2
Add --base to measure the plain base model (no adapter) for comparison.
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))      # repo root -> common

QUESTIONS = [
    "What is zero-shot translation?",
    "Which framework did Masubuchi et al. adopt for processing RGB inputs?",
    "How does RAG marginalize over retrieved latent documents when generating outputs?",
    "What does the Actor Model improve in per-flow processing?",
    "What proportion of the top ten documents retrieved by RAG contained a FEVER gold article?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base", action="store_true", help="no adapter")
    ap.add_argument("--max-new", type=int, default=None, help="override max_new_tokens")
    a = ap.parse_args()
    import torch
    from common.llm_client import SLMClient

    print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU: {torch.cuda.get_device_name(0)} | free before load {free/1e9:.2f} GB of {total/1e9:.2f} GB")
    t0 = time.time()
    llm = SLMClient(adapter_path=None if a.base else a.adapter)
    print(f"model loaded in {time.time()-t0:.0f} s")

    devs = {}
    for p in llm.model.parameters():
        devs[str(p.device)] = devs.get(str(p.device), 0) + p.numel()
    print("parameters by device:", {k: f"{v/1e9:.2f} B" for k, v in devs.items()})
    if any(d.startswith("cpu") for d in devs):
        print("  WARNING: part of the model sits on the CPU -> every token waits for it. This is the usual cause of 20+ s answers.")
    print("use_cache:", getattr(llm.model.generation_config, "use_cache", None))
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU after load: allocated {torch.cuda.memory_allocated()/1e9:.2f} GB | free {free/1e9:.2f} GB")

    ov = {"max_new_tokens": a.max_new} if a.max_new else {}
    llm.generate([{"role": "user", "content": "Hi"}], max_new_tokens=5)       # warm-up (first call is always slower)
    rows = []
    for q in QUESTIONS:
        r = llm.generate([{"role": "user", "content": q}], **ov)
        tps = r["output_tokens"] / r["latency_s"] if r["latency_s"] else 0
        rows.append((r["latency_s"], r["output_tokens"], tps))
        print(f"{r['latency_s']:6.1f} s | in {r['input_tokens']:4d} tok | out {r['output_tokens']:4d} tok | {tps:5.1f} tok/s | {q[:60]}")
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    avg = sum(r[0] for r in rows) / len(rows)
    tps = sum(r[2] for r in rows) / len(rows)
    print(f"\naverage {avg:.1f} s per answer, {tps:.1f} tokens/s")
    print("Reading: 4-bit Phi-4-mini on a healthy RTX 3050 gives roughly 10-25 tokens/s (a short answer in 1-3 s). "
          "Below 5 tokens/s means the GPU memory is full (Windows moves it to slow shared memory) or part of the model is on the CPU.")


if __name__ == "__main__":
    main()
