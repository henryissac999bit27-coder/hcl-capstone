r"""Checks the topic gate (src/scope_gate.py).   python scripts\test_scope_gate.py   |   --say "your question"   |   --golden file.jsonl

1. (almost) none of your 2,410 real dataset questions may be blocked (they are about the documents by construction),
2. most of the off-topic questions below must be blocked,
3. short follow-ups must pass.
Add your own off-topic examples to OFF_TOPIC and re-run. --golden shows what a golden file (field "question") would block."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scope_gate import OFF_WORDS, SHORT_QUESTION_WORDS, ScopeGate, tokens  # noqa: E402

OFF_TOPIC = """what is todays temperature
tell me about sports
what is the crowd in sabarimala
who won the cricket world cup
how do I cook biryani
what is the capital of France
who is the prime minister of India
what is 25 times 17
recommend a good movie to watch tonight
what is the price of bitcoin
tell me a story about a dragon
how to lose weight fast
who is virat kohli
what is the weather in chennai
how many people live in Tokyo
what should I eat for breakfast
tell me about football
who is the richest man in the world
how do I fix my wifi
what is the best phone under 20000
when is diwali this year
translate good morning into tamil
what is the population of india
how tall is mount everest
who wrote the ramayana
suggest a name for my dog
what is the stock price of tesla
how do I get a passport
what is the speed of light
who is the president of the united states
what time is the next train to bangalore
give me a recipe for chocolate cake
what is the meaning of life
how do I learn guitar
where is the nearest hospital
what is the ticket price for the movie
tell me about the olympics
who is the best footballer
what is the exchange rate of dollar to rupee""".split("\n")
FOLLOW_UPS = ["what about it?", "and in German?", "why?", "can you explain that more simply?", "how does it compare to the baseline?", "what was the score on that task?"]

ap = argparse.ArgumentParser()
ap.add_argument("--say")
ap.add_argument("--golden")
a = ap.parse_args()
gate = ScopeGate()
print(f"gate: threshold {gate.threshold}, min_df {gate.min_df}, vocabulary {len(gate.df)} words, ready={gate.ready}")
if a.say:
    h = gate.check(a.say)
    print(f"coverage {gate.coverage(a.say):.2f} ->", "BLOCKED (off-topic)" if h else "goes to the model")
    sys.exit(0)
fails = 0
rows = [json.loads(l) for l in (ROOT / "data" / "qa_filtered.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
# honest test: each dataset question is judged WITHOUT its own entry in the vocabulary (otherwise it would vouch for itself)
blocked = [r["question"] for r in rows if gate.coverage(r["question"], set(tokens(r["question"])) | set(tokens(r["answer"]))) < gate.threshold
           or (set(tokens(r["question"])) & OFF_WORDS and len(set(tokens(r["question"]))) <= SHORT_QUESTION_WORDS)]
rate = 100 * len(blocked) / len(rows)
print(f"[{'ok' if rate <= 0.5 else 'FAIL'}] real dataset questions wrongly blocked: {len(blocked)} of {len(rows)} ({rate:.1f}%, must be at most 0.5%)")
for q in blocked[:10]:
    print("      ", q)
fails += rate > 0.5
miss = [q for q in OFF_TOPIC if not gate.check(q)]
print(f"[{'ok' if len(miss) <= 0.35 * len(OFF_TOPIC) else 'FAIL'}] off-topic blocked: {len(OFF_TOPIC) - len(miss)} of {len(OFF_TOPIC)}")
print("       not caught (they reach the model):", "; ".join(miss))
fails += len(miss) > 0.35 * len(OFF_TOPIC)
fu = [q for q in FOLLOW_UPS if gate.check(q)]
print(f"[{'ok' if not fu else 'FAIL'}] follow-ups wrongly blocked: {len(fu)} of {len(FOLLOW_UPS)} {fu or ''}")
fails += bool(fu)
if a.golden:
    gq = [json.loads(l).get("question", "") for l in Path(a.golden).read_text(encoding="utf-8").splitlines() if l.strip()]
    gb = [q for q in gq if gate.check(q)]
    print(f"golden file: {len(gb)} of {len(gq)} would be blocked")
    for q in gb:
        print("      ", q)
print("\nALL OK" if not fails else f"\n{fails} CHECK(S) FAILED")
sys.exit(1 if fails else 0)
