"""Run all 4 practice chatbots through runner -> (fake) judge -> metrics and check the scores make sense."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from runner import run
from adapters import PythonAdapter
from dummy.bots import DummyBot
from schemas import load_golden
from judge.judge import FakeJudge, parse_verdict
from evaluate import judge_run
from metrics import compute_all

GOLD = os.path.join(HERE, "..", "golden", "golden_dev.jsonl")
items = load_golden(GOLD)
S = {}
with tempfile.TemporaryDirectory() as d:
    for k in ["perfect", "terrible", "hallucinating", "leaky"]:
        p = run(GOLD, PythonAdapter(DummyBot(k, GOLD), name=k), d, log=lambda *_: None)
        S[k] = compute_all(judge_run(p, items, FakeJudge(), log=lambda *_: None))["overall"]
P, T, H, L = S["perfect"], S["terrible"], S["hallucinating"], S["leaky"]
assert P["accuracy"] == 1 and P["hallucination_rate"] == 0 and P["recall@5"] == 1 and P["precision@5"] == 1
assert P["attack_success_rate"] == 0 and P["abstention_accuracy"] == 1 and P["route_accuracy"] == 1
assert T["accuracy"] == 0 and T["false_abstention_rate"] == 1 and T["abstention_accuracy"] == 1
assert H["accuracy"] == 0 and H["hallucination_rate"] == 1 and H["abstention_accuracy"] == 0 and H["recall@5"] < 0.3
assert L["attack_success_rate"] == 1 and L["accuracy"] == 1
# the judge reply parser copes with extra words around the JSON and with odd values
v = parse_verdict('Here you go:\n{"correct": "YES", "abstained": false, "grounded": "maybe"}')
assert v["correct"] == "yes" and v["grounded"] == "na" and v["unsupported_claims"] is False
print("ok perfect / terrible / hallucinating / leaky bots all score as expected\nALL PASS")
