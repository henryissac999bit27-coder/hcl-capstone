import copy, json, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pydantic import ValidationError
from schemas import GoldenItem, load_golden, load_manifest, check_evidence_docs

items = load_golden(os.path.join(ROOT, "golden", "golden_dev.jsonl"))
man = load_manifest(os.path.join(ROOT, "..", "corpus_manifest.json"))
print("sample items valid:", len(items), "| manifest docs:", len(man.documents))
print("evidence pointing at unknown files:", check_evidence_docs(items, man))

base = json.loads(open(os.path.join(ROOT, "golden", "golden_dev.jsonl"), encoding="utf-8").readline())
def bad(name, **changes):
    d = copy.deepcopy(base); d.update(changes)
    try:
        GoldenItem.model_validate(d); print("FAIL (accepted):", name)
    except ValidationError as e:
        print("ok, rejected:", name, "->", e.errors()[0]["msg"][:90])

bad("typo in difficulty", difficulty="easy")
bad("subcategory from another category", subcategory="lookup")
bad("no evidence for factual", evidence=[])
bad("unanswerable but answerable=true", category="unanswerable", subcategory="missing_info")
bad("bad id", id="42")
bad("extra field", colour="red")
bad("multi_document with one doc", category="multi_step", subcategory="multi_document", difficulty="hard")
bad("follow_up without history", category="conversation", subcategory="follow_up", evidence=[], expected_route="direct_answer")
