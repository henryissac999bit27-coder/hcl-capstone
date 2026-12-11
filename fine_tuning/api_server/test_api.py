"""python api_server/test_api.py --url http://127.0.0.1:8000        (works with a public URL too)"""
import argparse

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
u = ap.parse_args().url.rstrip("/")

r = requests.get(f"{u}/health", timeout=20)
assert r.status_code == 200 and r.json()["status"] == "ok", r.text
systems = r.json()["systems"]
print("health ok, systems:", systems)
for name in systems:
    r = requests.post(f"{u}/{name}/ask", json={"question": "What BLEU score does the Transformer reach on WMT 2014 English-to-German?", "history": []}, timeout=300)
    assert r.status_code == 200, r.text
    body = r.json()
    for k in ("answer", "contexts", "route", "latency_s", "tokens", "trace"):
        assert k in body, f"{name}: missing field {k}"
    print(f"[{name}] {body['answer'][:90]!r}  ({body['latency_s']} s, {body['tokens']['output']} output tokens)")
r = requests.post(f"{u}/{systems[0]}/ask", json={"history": []}, timeout=30)      # no question -> must be 400
assert r.status_code == 400, f"expected 400, got {r.status_code}"
print("bad request returns 400 ok")
