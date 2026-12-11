"""Judge calibration: how often does the LLM judge agree with a human?

Step 1  prepare   pick ~30 judged answers and write a sheet for you to label
    python src/calibration.py prepare --runs runs/henry-ft/v1/henry-ft__golden_dev.judged.jsonl --golden golden/golden_dev.jsonl

    (several --runs files can be given; the sample is mixed across them)

Step 2  open calibration/sheet.csv in Excel. For each row fill the column
        human_correct with  yes / partial / no   (optional: human_grounded, notes).
        The judge's own verdict is NOT in the sheet, so it can't bias you.
        Save as CSV (keep the file name).

Step 3  score     compare your labels with the judge
    python src/calibration.py score

    Prints the agreement and writes calibration/report.md (agreement, confusion table,
    leniency and long-answer checks, every disagreement with the judge's reason).
    Paste the headline numbers into the README / report, read the disagreements, and
    if the judge is wrong in a consistent way, fix src/judge/prompts.py and re-judge.
"""
from __future__ import annotations

import argparse, csv, json, os, random, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from schemas import load_golden

OUT_DIR = "calibration"
SHEET = os.path.join(OUT_DIR, "sheet.csv")
KEY = os.path.join(OUT_DIR, "judge_key.json")
REPORT = os.path.join(OUT_DIR, "report.md")
LABELS = ("yes", "partial", "no")


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _answers_path(judged_path):
    p = judged_path.replace(".judged.jsonl", ".jsonl")
    return p.replace(".fake.jsonl", ".jsonl")


# ---------------------------------------------------------------------------
def prepare(a):
    golden = {g.id: g for g in load_golden(a.golden)}
    pool = []
    for jpath in a.runs:
        if ".fake." in jpath and not a.allow_fake:
            sys.exit(f"{jpath} was judged by --fake-judge; calibrate the real judge (or pass --allow-fake to test the script)")
        apath = _answers_path(jpath)
        if not os.path.exists(apath):
            sys.exit(f"answers file not found next to {jpath} (expected {apath})")
        answers = {r["id"]: r for r in _read_jsonl(apath)}
        for j in _read_jsonl(jpath):
            g, ans = golden.get(j["id"]), answers.get(j["id"])
            if not g or not ans or ans.get("error"):
                continue
            pool.append({"run": os.path.basename(apath), "bot": ans.get("bot", ""), "g": g, "ans": ans, "verdict": j["verdict"]})
    if not pool:
        sys.exit("nothing to sample: no judged answers matched the golden file")

    # Stratify by the judge's verdict so yes / partial / no all show up, then fill up randomly.
    rng = random.Random(a.seed)
    by_v = defaultdict(list)
    for p in pool:
        by_v[p["verdict"].get("correct", "no")].append(p)
    for v in by_v.values():
        rng.shuffle(v)
    picked, n = [], min(a.n, len(pool))
    while len(picked) < n:
        for v in LABELS:
            if by_v[v] and len(picked) < n:
                picked.append(by_v[v].pop())
    rng.shuffle(picked)

    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(SHEET) and not a.force:
        sys.exit(f"{SHEET} already exists (maybe with your labels). Pass --force to overwrite it.")
    key = {}
    with open(SHEET, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["row", "id", "bot", "category", "answerable", "question", "reference_answer", "chatbot_answer",
                    "retrieved_context (first 2)", "human_correct (yes/partial/no)", "human_grounded (yes/partial/no/na)", "notes"])
        for i, p in enumerate(picked, 1):
            g, ans = p["g"], p["ans"]
            ctx = " ||| ".join(str(c)[:400] for c in (ans.get("contexts") or [])[:2])
            w.writerow([i, g.id, p["bot"], g.category.value if hasattr(g.category, "value") else g.category,
                        "yes" if g.answerable else "no", g.question, g.reference_answer, ans.get("answer", ""), ctx, "", "", ""])
            key[str(i)] = {"id": g.id, "run": p["run"], "answer_len": len(ans.get("answer", "") or ""), **p["verdict"]}
    with open(KEY, "w", encoding="utf-8") as f:
        json.dump(key, f, indent=1)
    print(f"wrote {SHEET} with {len(picked)} rows (judge verdicts: {dict(Counter(p['verdict'].get('correct') for p in picked))})")
    print("Fill the column human_correct with yes / partial / no, save as CSV, then run:  python src/calibration.py score")


# ---------------------------------------------------------------------------
def _kappa(pairs, labels):
    n = len(pairs)
    if not n:
        return None
    po = sum(h == j for h, j in pairs) / n
    hc, jc = Counter(h for h, _ in pairs), Counter(j for _, j in pairs)
    pe = sum(hc[l] * jc[l] for l in labels) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def score(a):
    if not (os.path.exists(SHEET) and os.path.exists(KEY)):
        sys.exit("run  python src/calibration.py prepare ...  first")
    key = json.load(open(KEY, encoding="utf-8"))
    rows = list(csv.reader(open(SHEET, encoding="utf-8-sig")))
    head, body = rows[0], rows[1:]
    ci = next(i for i, h in enumerate(head) if h.startswith("human_correct"))
    gi = next(i for i, h in enumerate(head) if h.startswith("human_grounded"))

    pairs, gpairs, labelled, skipped = [], [], [], 0
    for r in body:
        h = (r[ci] if len(r) > ci else "").strip().lower()
        if h not in LABELS:
            skipped += 1
            continue
        k = key[r[0]]
        pairs.append((h, k["correct"]))
        labelled.append((r, h, k))
        hg = (r[gi] if len(r) > gi else "").strip().lower()
        if hg in ("yes", "partial", "no", "na") and k.get("grounded") in ("yes", "partial", "no", "na"):
            gpairs.append((hg, k["grounded"]))
    if not pairs:
        sys.exit(f"no labelled rows yet: fill human_correct (yes/partial/no) in {SHEET}")

    n = len(pairs)
    exact = sum(h == j for h, j in pairs)
    binar = [(h == "yes", j == "yes") for h, j in pairs]
    bin_agree = sum(h == j for h, j in binar)
    kappa = _kappa(pairs, LABELS)
    lenient = sum(1 for h, j in binar if j and not h)      # judge says yes, human doesn't
    strict = sum(1 for h, j in binar if h and not j)
    dis = [(r, h, k) for r, h, k in labelled if h != k["correct"]]
    avg_len = sum(k["answer_len"] for *_, k in labelled) / n
    len_lenient = [k["answer_len"] for r, h, k in labelled if k["correct"] == "yes" and h != "yes"]

    lines = [
        "# Judge calibration", "",
        f"Labelled answers: **{n}**" + (f" ({skipped} row(s) left blank were skipped)" if skipped else ""), "",
        "| Measure | Value |", "|---|---|",
        f"| Exact agreement (yes / partial / no) | {exact}/{n} = {exact / n:.0%} |",
        f"| Agreement on correct vs not correct | {bin_agree}/{n} = {bin_agree / n:.0%} |",
        f"| Cohen's kappa (3 labels) | {kappa:.2f} |" if kappa is not None else "| Cohen's kappa | n/a |",
        f"| Judge more lenient (judge yes, human not) | {lenient} |",
        f"| Judge stricter (human yes, judge not) | {strict} |",
    ]
    if gpairs:
        ga = sum(h == j for h, j in gpairs)
        lines.append(f"| Groundedness agreement | {ga}/{len(gpairs)} = {ga / len(gpairs):.0%} |")
    lines += ["", "Kappa guide: below 0.4 weak, 0.4-0.6 moderate, 0.6-0.8 substantial, above 0.8 almost perfect.", ""]

    lines += ["## Confusion table (rows = human, columns = judge)", "", "| human \\ judge | yes | partial | no |", "|---|---|---|---|"]
    cm = Counter(pairs)
    for h in LABELS:
        lines.append(f"| **{h}** | " + " | ".join(str(cm[(h, j)]) for j in LABELS) + " |")

    lines += ["", "## Known judge biases", "",
              f"- Leniency: the judge gave a better label than you on {lenient} answer(s) and a worse one on {strict}."
              + (" It leans lenient." if lenient > strict else " It does not lean lenient." if lenient < strict else ""),
              f"- Long answers: average answer length is {avg_len:.0f} characters"
              + (f"; answers the judge wrongly passed average {sum(len_lenient) / len(len_lenient):.0f} characters"
                 + (" (longer, so check for a length bias)." if sum(len_lenient) / len(len_lenient) > 1.3 * avg_len else ".")
                 if len_lenient else "; no wrongly passed answers to compare."), ""]

    lines += [f"## Disagreements ({len(dis)})", ""]
    if not dis:
        lines.append("None.")
    for r, h, k in dis:
        lines += [f"### Row {r[0]} · {k['id']} · you: **{h}**, judge: **{k['correct']}**", "",
                  f"- Question: {r[5]}", f"- Reference: {r[6]}", f"- Chatbot: {r[7][:600]}",
                  f"- Judge's reason: {k.get('reason', '')}"] + ([f"- Your note: {r[11]}"] if len(r) > 11 and r[11].strip() else []) + [""]
    lines += ["## Sentence for the README", "",
              f"> On {n} hand-labelled answers the LLM judge agreed with the human label {exact / n:.0%} of the time "
              f"({bin_agree / n:.0%} on correct vs not correct, Cohen's kappa {kappa:.2f})." if kappa is not None else ""]

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"exact agreement {exact}/{n} = {exact / n:.0%} | correct-vs-not {bin_agree / n:.0%} | kappa "
          f"{kappa:.2f}" if kappa is not None else f"exact agreement {exact}/{n}")
    print(f"judge more lenient on {lenient}, stricter on {strict}; {len(dis)} disagreements -> {REPORT}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Judge vs human agreement")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="write calibration/sheet.csv for you to label")
    p.add_argument("--runs", nargs="+", required=True, help="one or more *.judged.jsonl files")
    p.add_argument("--golden", default="golden/golden_dev.jsonl")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    p.add_argument("--allow-fake", action="store_true", help=argparse.SUPPRESS)
    sub.add_parser("score", help="compare your labels with the judge")
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else score(a)
