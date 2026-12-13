"""Serve a dummy bot over HTTP (POST /ask) so the HTTP adapter can be tested end to end.
   python serve.py perfect ../../golden/golden_dev.jsonl 8000
Response shape is deliberately *different* from the adapter's standard one (nested), to prove config mapping works.
"""
import json, sys, os, time
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dummy.bots import DummyBot


def make_server(kind, golden, port, delay=0.0):
    bot = DummyBot(kind, golden)

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/ask":
                self.send_response(404); self.end_headers(); return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(delay)
            out = bot(body["question"], body.get("history", []))
            payload = {"result": {"text": out.get("answer", ""),
                                  "sources": [{"text": c} for c in out.get("contexts", [])],
                                  "route": out.get("route")},
                       "usage": {"total_tokens": (out.get("tokens") or {}).get("total")}}
            data = json.dumps(payload).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def log_message(self, *a): pass

    return HTTPServer(("127.0.0.1", port), H)


if __name__ == "__main__":
    kind, golden, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
    make_server(kind, golden, port).serve_forever()
