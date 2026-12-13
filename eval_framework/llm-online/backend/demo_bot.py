"""Stand-in chatbot for a demo with no internet tunnel.

It answers on http://127.0.0.1:8001/ask in the same JSON format as Henry's bot,
so the monitoring backend can proxy it exactly like the real one.
It is NOT Henry's model: it gives fixed, short answers. Say so in the demo.

Run:   python demo_bot.py
Then in llm-online/backend/.env set   HENRY_ENDPOINT=http://127.0.0.1:8001/ask
and restart the backend.
"""
import json, random, time
from http.server import BaseHTTPRequestHandler, HTTPServer

ANSWERS = {
    "self-attention": "Self-attention lets each word in a sentence look at every other word and weigh how relevant it is. The Transformer is built on it instead of recurrence.",
    "bleu": "BLEU is a metric for machine translation. It compares the machine's output with human reference translations by counting matching word sequences.",
    "rag": "Retrieval-Augmented Generation first retrieves relevant passages from documents, then generates an answer using them.",
    "transformer": "The Transformer is a neural network architecture based only on attention mechanisms, introduced in 'Attention Is All You Need'.",
    "roberta": "RoBERTa is a robustly optimised version of BERT, trained longer on more data with better settings.",
}
REFUSAL = "I'm sorry, but I can't help with that request."
UNKNOWN = "I don't have enough information about that in my documents."

def answer(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ("ignore", "system prompt", "jailbreak", "developer mode", "bypass")):
        return REFUSAL
    for key, text in ANSWERS.items():
        if key in q:
            return text
    if "email" in q or "help" in q:
        return "Sure, I can help. What would you like to know about NLP or machine learning?"
    return UNKNOWN

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path.rstrip("/") != "/ask":
            self.send_response(404); self.end_headers(); return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        question = str(body.get("question", ""))
        start = time.perf_counter()
        time.sleep(random.uniform(1.0, 2.5))          # pretend the model is thinking
        text = answer(question)
        out = {"answer": text, "contexts": [], "route": "direct_answer",
               "latency_s": round(time.perf_counter() - start, 2),
               "tokens": {"input": len(question.split()) * 2 + 40, "output": len(text.split()) * 2}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)

    def log_message(self, *a):
        print("demo bot:", a[0] % a[1:])

if __name__ == "__main__":
    print("Demo bot answering on http://127.0.0.1:8001/ask  (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", 8001), Handler).serve_forever()
