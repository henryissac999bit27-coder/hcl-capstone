"""Try follow-up questions against a running server and READ the answers (there is no automatic score for 'wisely').

    python scripts/test_memory.py                                   # http://127.0.0.1:8000
    python scripts/test_memory.py --url https://<tunnel-address>

Each scenario is a short chat. The history is built the same way as the chat page (last 10 exchanges). For every follow-up look at:
did the answer use what the earlier turn was about ("it", "that", "the same metric") and not answer a different thing?
"""
import argparse
import sys

import requests

SCENARIOS = {
    "follow-up with 'it'": ["What is the Transformer?", "What BLEU score does it reach on WMT 2014 English-to-German?",
                            "And on English-to-French?"],
    "follow-up on a concept": ["What is zero-shot translation?", "How is it different from zero-resource translation?"],
    "metric then detail": ["What is the BLEU metric?", "What does it measure?", "Why is it used for machine translation?"],
    "topic switch (must NOT carry the old topic)": ["What is the Transformer?", "What is zero-shot translation?"],
    "small talk in the middle (must not break the chat)": ["What is the BLEU metric?", "thanks", "What does it measure?"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    for name, questions in SCENARIOS.items():
        print(f"\n=== {name}")
        history = []
        for q in questions:
            r = requests.post(a.url.rstrip("/") + "/ask", json={"question": q, "history": history[-20:]}, timeout=300)
            if r.status_code != 200:
                print(f"  HTTP {r.status_code}: {r.text[:200]}")
                return 1
            j = r.json()
            tag = "  [quick reply]" if j.get("route") == "small_talk" else ""
            print(f"  Q: {q}\n  A: {j['answer']}   ({j['latency_s']:.1f}s, in={j['tokens']['input']} tok){tag}")
            if j.get("route") != "small_talk":                                  # same rule as the chat page
                history += [{"role": "user", "content": q}, {"role": "assistant", "content": j["answer"]}]
    print("\nRead the answers: follow-ups should clearly refer to the earlier topic; 'in=' (input tokens) grows with the history.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
