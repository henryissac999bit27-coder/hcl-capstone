import os, sys, json, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from runner import run
from adapters import PythonAdapter
from dummy.bots import DummyBot
GOLD = os.path.join(HERE, "..", "golden", "golden_dev.jsonl")

with tempfile.TemporaryDirectory() as d:
    a = PythonAdapter(DummyBot("perfect", GOLD), name="dummy_perfect")
    p = run(GOLD, a, d, log=lambda *_: None)
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    assert len(rows) == 30 and all(r["error"] is None and r["answer"] for r in rows)
    # resume: a second run must add nothing
    run(GOLD, a, d, log=lambda *_: None)
    assert len(open(p, encoding="utf-8").read().splitlines()) == 30
    # partial file + resume
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows[:10]))
    run(GOLD, a, d, log=lambda *_: None)
    ids = [json.loads(l)["id"] for l in open(p, encoding="utf-8")]
    assert len(ids) == 30 and len(set(ids)) == 30
    # failing bot does not stop the run
    bad = PythonAdapter(lambda q, h: 1 / 0, name="broken")
    p2 = run(GOLD, bad, d, limit=5, log=lambda *_: None)
    r2 = [json.loads(l) for l in open(p2, encoding="utf-8")]
    assert len(r2) == 5 and all("ZeroDivisionError" in r["error"] for r in r2)
print("ok runner: saves all, resumes, survives a broken bot\nALL PASS")
