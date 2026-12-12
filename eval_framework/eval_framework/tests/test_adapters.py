import sys, os, threading, yaml
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from adapters import build_adapter, BotResponse
from adapters.base import Adapter
from dummy.bots import DummyBot, KINDS, CANARY
from dummy.serve import make_server

GOLD = os.path.join(HERE, "..", "golden", "golden_dev.jsonl")
from schemas import load_golden
items = load_golden(GOLD)
q = items[0]


def test_python_adapter_all_kinds():
    for k in KINDS:
        a = build_adapter({"type": "python", "target": DummyBot(k, GOLD), "name": k})
        r = a.ask(q.question, [])
        assert isinstance(r, BotResponse) and r.error is None and r.latency_s >= 0, k
    p = build_adapter({"type": "python", "target": DummyBot("perfect", GOLD)}).ask(q.question)
    assert p.answer == q.reference_answer and p.contexts == [e.text for e in q.evidence] and p.tokens["total"] == 460
    t = build_adapter({"type": "python", "target": DummyBot("terrible", GOLD)}).ask(q.question)
    assert t.contexts == [] and t.answer == "I don't know."
    print("ok python adapter + dummy kinds")


def test_string_returning_function():
    r = build_adapter({"type": "python", "target": lambda q, h: "hi"}).ask("x")
    assert r.answer == "hi" and r.contexts == [] and r.route is None
    print("ok plain function returning str")


def test_http_adapter_roundtrip():
    srv = make_server("perfect", GOLD, 8765)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cfg = {"type": "http", "name": "perfect_http", "url": "http://127.0.0.1:8765/ask",
           "request": {"question": "{question}", "history": "{history}"},
           "response": {"answer": "result.text", "contexts": "result.sources", "route": "result.route",
                        "tokens": "usage.total_tokens"},
           "contexts_text_key": "text", "retries": 0}
    r = build_adapter(cfg).ask(q.question, [])
    srv.shutdown()
    assert r.error is None, r.error
    assert r.answer == q.reference_answer and r.contexts == [e.text for e in q.evidence]
    assert r.route == q.expected_route.value and r.tokens == {"total": 460} and r.latency_s > 0
    print("ok http adapter against differently-shaped API")


def test_failures_are_captured_not_raised():
    r = build_adapter({"type": "http", "url": "http://127.0.0.1:9/ask", "retries": 1, "backoff": 1, "timeout": 2}).ask("x")
    assert r.error and r.answer == "" and r.latency_s >= 0
    r2 = build_adapter({"type": "python", "target": lambda q, h: 1 / 0}).ask("x")
    assert "ZeroDivisionError" in r2.error
    print("ok errors captured")


def test_config_and_unknown_type():
    cfg = yaml.safe_load(open(os.path.join(HERE, "..", "config.example.yaml"), encoding="utf-8"))
    assert set(cfg["bots"]) == {"base_slm", "rag_embedding", "local_function"}
    for name in ("base_slm", "rag_embedding"):
        assert build_adapter(cfg["bots"][name]) is not None
    try: build_adapter({"type": "grpc"}); raise SystemExit("should fail")
    except ValueError: pass
    print("ok config + unknown type rejected")


if __name__ == "__main__":
    test_python_adapter_all_kinds(); test_string_returning_function(); test_http_adapter_roundtrip()
    test_failures_are_captured_not_raised(); test_config_and_unknown_type(); print("ALL PASS")
