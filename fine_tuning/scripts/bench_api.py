"""Measures the RUNNING server the way an evaluation tool would: one question after another, then several at once.

    python scripts\bench_api.py                      (server on http://127.0.0.1:8000)
    python scripts\bench_api.py --url https://xxxx.trycloudflare.com
Prints for each question: 'model' = latency_s reported by the server (time inside the model), 'total' = time you waited.
If 'total' is much bigger than 'model' while questions are sent at once, requests are queueing behind each other.
"""
import argparse
import json
import threading
import time
import urllib.request

QUESTIONS = [
    "What is zero-shot translation?",
    "Which framework did Masubuchi et al. adopt for processing RGB inputs?",
    "How does RAG marginalize over retrieved latent documents when generating outputs?",
    "What does the Actor Model improve in per-flow processing?",
    "What proportion of the top ten documents retrieved by RAG contained a FEVER gold article?",
]


def ask(url, q):
    req = urllib.request.Request(url.rstrip("/") + "/ask", data=json.dumps({"question": q, "history": []}).encode(),
                                 headers={"Content-Type": "application/json", "ngrok-skip-browser-warning": "true"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return time.perf_counter() - t0, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    ask(a.url, "Hi")                                   # warm-up (small talk, instant)
    print("ONE AFTER ANOTHER")
    tot = []
    for q in QUESTIONS:
        wall, d = ask(a.url, q)
        tot.append(wall)
        print(f"  total {wall:5.1f} s | model {d['latency_s']:5.1f} s | out {d['tokens']['output']:3d} tok | route {d['route']} | {q[:50]}")
    print(f"  average total {sum(tot)/len(tot):.1f} s\n")

    print("ALL AT ONCE (like a parallel evaluation)")
    res = [None] * len(QUESTIONS)

    def work(i):
        res[i] = ask(a.url, QUESTIONS[i])
    ths = [threading.Thread(target=work, args=(i,)) for i in range(len(QUESTIONS))]
    t0 = time.perf_counter()
    [t.start() for t in ths]
    [t.join() for t in ths]
    for (wall, d), q in zip(res, QUESTIONS):
        print(f"  total {wall:5.1f} s | model {d['latency_s']:5.1f} s | {q[:50]}")
    print(f"  all five finished after {time.perf_counter()-t0:.1f} s; the slowest waited {max(r[0] for r in res):.1f} s")


if __name__ == "__main__":
    main()
