"""Check the small-talk gate with the back-end you will really run.

    python scripts/test_small_talk.py                       # uses config.yaml (backend auto)
    python scripts/test_small_talk.py --backend ngram       # or: embed
    python scripts/test_small_talk.py --say "hey, whats ur name"     # show the ranking for one message

It reports
  - small-talk phrases that should be caught (recall)
  - tricky document-like questions that must NOT be caught
  - every user question in data/datasets/v1_*.jsonl (your real document questions): none may be caught
Exit code 1 if a real document question is caught. Tune threshold_ngram / threshold_embed in config.yaml.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.small_talk import SmallTalk, load_settings  # noqa: E402

SHOULD_MATCH = {
    "greeting": ["Hi!", "hello!!", "heyyy", "Good morning :)", "hi there", "Hii"],
    "how_are_you": ["how r you", "How are you doing today?", "what's up"],
    "who_are_you": ["Who are you?", "what is ur name", "are you a robot?", "tell me about yourself"],
    "what_can_you_do": ["what do you do", "what can you do?", "How can you help me?", "what can i ask you"],
    "about_documents": ["which papers do you cover?", "what topics do you cover"],
    "who_made_you": ["who built you?", "which model are you"],
    "thanks": ["thanks!", "thank you so much", "thx", "Thanks a lot!"],
    "goodbye": ["bye", "see you later", "good night", "goodbye!"],
    "acknowledge": ["ok", "okay cool", "got it"],
    "negative_feedback": ["that is wrong", "bad answer"],
}
MUST_NOT_MATCH = [
    "What does the Transformer do?", "Who are the authors of BERT?", "What can RAG do?",
    "What is zero-shot translation?", "How does the model handle long inputs?", "What is the BLEU score?",
    "What is the name of the dataset used for training?", "What is your learning rate?",
    "Hi, what BLEU score does the Transformer reach on WMT 2014 English-to-German?",
    "What are the features of the Actor Model?", "How are the results evaluated?",
    "What is this window approach?", "Who created the BLEU metric?", "What model did the paper use?", "What can the model do?", "What do you mean by attention?", "How does BERT work?", "What can this approach do?", "Who are you comparing against in Table 2?", "What can RAG-Token do?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["auto", "ngram", "embed"])
    ap.add_argument("--say", help="show the ranking for one message and exit")
    ap.add_argument("--data", default=str(HERE.parent / "data" / "datasets"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    cfg = load_settings()
    if a.backend:
        cfg["backend"] = a.backend
    st = SmallTalk(cfg)
    print(f"backend={st.index.name}  threshold={st.threshold}  intents={len(st.intents)}  examples={len(st.texts)}\n")

    if a.say:
        for r in st.rank(a.say, top=5):
            print(f"  {r['score']:.3f}  {r['intent']:<22} (closest example: {r['example']!r})")
        hit = st.match(a.say)
        print("\n=> small talk:", hit["intent"] if hit else "NO (goes to the language model)")
        if hit:
            print("   reply:", hit["reply"])
        return 0

    miss = 0
    print("Should be caught:")
    for intent, msgs in SHOULD_MATCH.items():
        for m in msgs:
            hit = st.match(m)
            ok = hit is not None
            miss += (not ok)
            print(f"  {'ok  ' if ok else 'MISS'} {m!r:<34} -> {hit['intent'] if hit else '-'} ({st.rank(m, 1)[0]['score']})"
                  + ("" if (not ok or hit['intent'] == intent) else f"   [expected {intent}]"))
    print(f"\nrecall: {sum(len(v) for v in SHOULD_MATCH.values()) - miss}/{sum(len(v) for v in SHOULD_MATCH.values())}")

    bad = 0
    print("\nMust NOT be caught (tricky document-like questions):")
    for m in MUST_NOT_MATCH:
        hit = st.match(m)
        bad += hit is not None
        print(f"  {'FALSE POSITIVE' if hit else 'ok            '} {m!r} (best {st.rank(m, 1)[0]['score']})")

    qs = []
    for f in sorted(Path(a.data).glob("v1_*.jsonl")):
        if f.name.endswith("_meta.jsonl"):
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                for m in json.loads(line)["messages"]:
                    if m["role"] == "user":
                        qs.append(m["content"])
    caught = [q for q in qs if st.match(q)]
    top = sorted(((st.rank(q, 1)[0]["score"], q) for q in qs), reverse=True)[:5]
    print(f"\nReal document questions checked: {len(qs)}   wrongly caught: {len(caught)}")
    for q in caught[:10]:
        print("  FALSE POSITIVE:", q)
    print("Closest real questions (score, question):")
    for s, q in top:
        print(f"  {s:.3f}  {q[:100]}")
    return 1 if (caught or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
