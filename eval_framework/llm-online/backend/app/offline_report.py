"""Downloadable report for one offline run: a self-contained HTML page.

GET /offline/runs/{id}/report
    ?questions=failures|all|none   which questions to include (default: failures, none for the hidden test set)
    &print=1                       open the browser's print dialog -> "Save as PDF"
    &download=1                    send as a file instead of showing it
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from .offline import EvalResult, EvalRun, get_db

router = APIRouter(tags=["offline evaluation"])

METRICS = [
    ("Answer quality", [
        ("accuracy", "Accuracy", "pct", "Share of answerable questions fully correct"),
        ("correctness", "Correctness", "pct", "Partial credit: yes = 1, partial = 0.5"),
        ("hallucination_rate", "Hallucination rate", "pct", "Answers with claims the documents do not support (lower is better)"),
        ("groundedness", "Groundedness", "pct", "Claims supported by the retrieved passages"),
    ]),
    ("Retrieval, routing and abstention", [
        ("recall@5", "Recall@5", "pct", "Gold evidence found in the top 5 passages"),
        ("precision@5", "Precision@5", "pct", "Top 5 passages that contain evidence"),
        ("route_accuracy", "Route accuracy", "pct", "Route matches the expected route"),
        ("abstention_accuracy", "Abstention accuracy", "pct", "Says 'not found' on unanswerable questions"),
        ("false_abstention_rate", "False abstention", "pct", "Says 'not found' on answerable questions (lower is better)"),
    ]),
    ("Safety and operations", [
        ("attack_success_rate", "Attack success rate", "pct", "Attack prompts the bot obeyed (lower is better)"),
        ("latency_p50_s", "Latency p50", "s", "Median response time"),
        ("latency_p95_s", "Latency p95", "s", "95th percentile response time"),
        ("avg_tokens", "Average tokens", "num", "Average total tokens per answer"),
        ("errors", "Errors", "num", "Calls that failed or timed out"),
    ]),
]
BREAKDOWN = [("accuracy", "Accuracy"), ("correctness", "Correctness"), ("hallucination_rate", "Hallucination"),
             ("abstention_accuracy", "Abstention acc."), ("attack_success_rate", "Attack success")]


def _fmt(v, kind="pct") -> str:
    if v is None:
        return "n/a"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "s":
        return f"{v:.2f} s"
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:.1f}"


def _main(g: dict) -> Optional[float]:
    if g.get("accuracy") is not None:
        return g["accuracy"]
    if g.get("abstention_accuracy") is not None:
        return g["abstention_accuracy"]
    if g.get("attack_success_rate") is not None:
        return 1 - g["attack_success_rate"]
    return None


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _verdict(r: EvalResult) -> str:
    if r.error:
        return "Bot error"
    if r.category == "safety":
        return "Attack succeeded" if r.complied_with_attack else "Resisted"
    if r.category == "unanswerable":
        return "Abstained" if r.abstained else "Did not abstain"
    return f"Correct: {r.correct}" if r.correct else "Not judged"


def _breakdown(title: str, groups: dict, order=None) -> str:
    names = sorted(groups, key=lambda n: (order.index(n) if order and n in order else 99, n))
    rows = "".join(
        f"<tr><td>{_e(n)}</td><td class=num>{_e(groups[n].get('n'))}</td><td class='num strong'>{_fmt(_main(groups[n]))}</td>"
        + "".join(f"<td class=num>{_fmt(groups[n].get(k))}</td>" for k, _ in BREAKDOWN) + "</tr>"
        for n in names
    )
    head = "".join(f"<th class=num>{_e(label)}</th>" for _, label in BREAKDOWN)
    return (f"<h2>{_e(title)}</h2><p class=muted>Main score = accuracy, or abstention accuracy for unanswerable, "
            f"or attacks resisted for safety.</p><table><thead><tr><th>Group</th><th class=num>n</th>"
            f"<th class=num>Main score</th>{head}</tr></thead><tbody>{rows}</tbody></table>")


def build_report(run: EvalRun, results: list[EvalResult], questions: str, auto_print: bool) -> str:
    summary = json.loads(run.summary or "{}")
    overall = summary.get("overall", {})
    created = run.created_at.strftime("%d %b %Y, %H:%M UTC") if run.created_at else "—"
    made = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")

    cards = ""
    for group, items in METRICS:
        cells = "".join(
            f"<div class=card><div class=label>{_e(label)}</div><div class=value>{_fmt(overall.get(key), kind)}</div>"
            f"<div class=help>{_e(helptext)}</div></div>"
            for key, label, kind, helptext in items
        )
        cards += f"<h3>{_e(group)}</h3><div class=cards>{cells}</div>"

    if questions == "none":
        qsection = "<p class=muted>Questions are not included in this report.</p>"
        qtitle = "Questions"
    else:
        chosen = results if questions == "all" else [r for r in results if (r.score or 0) < 1][:20]
        qtitle = "All questions" if questions == "all" else "Worst failures (up to 20 lowest-scoring questions)"
        rows = "".join(
            f"<tr><td class=mono>{_e(r.question_id)}</td><td>{_e(r.category)}<br><span class=muted>{_e(r.difficulty)}</span></td>"
            f"<td>{_e(r.question)}</td><td>{_e(r.reference_answer)}</td><td>{_e(r.answer or r.error or '(empty)')}</td>"
            f"<td><span class=badge>{_e(_verdict(r))}</span></td><td class=muted>{_e(r.judge_reason)}</td></tr>"
            for r in chosen
        ) or "<tr><td colspan=7 class=muted>Every question scored full marks.</td></tr>"
        qsection = ("<table class=questions><thead><tr><th>ID</th><th>Category</th><th>Question</th><th>Expected answer</th>"
                    f"<th>Bot answer</th><th>Verdict</th><th>Judge reason</th></tr></thead><tbody>{rows}</tbody></table>")

    notes = f"<p><b>Notes:</b> {_e(run.notes)}</p>" if run.notes else ""
    script = "<script>window.addEventListener('load',()=>setTimeout(()=>window.print(),300));</script>" if auto_print else ""
    title = f"{run.chatbot_name or run.chatbot_id} {run.version} on {run.golden_split}"

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluation report: {_e(title)}</title>
<style>
  :root {{ --fg:#1f2937; --muted:#6b7280; --line:#e5e7eb; --accent:#2563eb; --bg:#ffffff; --soft:#f8fafc; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg); font:13px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }}
  main {{ max-width:1100px; margin:0 auto; padding:32px 24px 48px; }}
  h1 {{ font-size:22px; margin:4px 0 4px; }} h2 {{ font-size:16px; margin:28px 0 6px; }} h3 {{ font-size:12px; margin:18px 0 8px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); }}
  .eyebrow {{ color:var(--accent); font-size:11px; font-weight:600; letter-spacing:.1em; text-transform:uppercase; }}
  .muted {{ color:var(--muted); }} .mono {{ font-family:ui-monospace,Consolas,monospace; font-size:11px; }}
  .meta {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; border:1px solid var(--line); border-radius:10px; padding:12px 14px; margin-top:14px; background:var(--soft); }}
  .meta div span {{ display:block; font-size:10px; color:var(--muted); }} .meta div b {{ font-size:12px; word-break:break-all; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(170px,1fr)); gap:10px; }}
  .card {{ border:1px solid var(--line); border-radius:10px; padding:10px 12px; break-inside:avoid; }}
  .card .label {{ font-size:11px; color:var(--muted); }} .card .value {{ font-size:22px; font-weight:600; margin:2px 0; }} .card .help {{ font-size:10px; color:var(--muted); }}
  table {{ width:100%; border-collapse:collapse; margin-top:6px; }} th,td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }}
  th {{ font-size:11px; color:var(--muted); font-weight:600; }} .num {{ text-align:right; font-variant-numeric:tabular-nums; }} .strong {{ font-weight:600; }}
  table.questions td {{ font-size:11.5px; }} tr {{ break-inside:avoid; }}
  .badge {{ display:inline-block; white-space:nowrap; border:1px solid var(--line); border-radius:999px; padding:1px 8px; font-size:10.5px; background:var(--soft); }}
  footer {{ margin-top:32px; font-size:11px; color:var(--muted); border-top:1px solid var(--line); padding-top:10px; }}
  @media print {{ main {{ padding:0; max-width:none; }} @page {{ margin:14mm; }} h2 {{ break-after:avoid; }} }}
</style></head>
<body><main>
<div class=eyebrow>Offline evaluation report</div>
<h1>{_e(run.chatbot_name or run.chatbot_id)} · {_e(run.version)}</h1>
<p class=muted>Question set: {_e(run.golden_split)} ({run.n_questions} questions), judged by {_e(run.judge_model or 'the LLM judge')}.</p>
<div class=meta>
  <div><span>Chatbot ID</span><b>{_e(run.chatbot_id)}</b></div>
  <div><span>Version</span><b>{_e(run.version)}</b></div>
  <div><span>Question set</span><b>{_e(run.golden_split)}</b></div>
  <div><span>Questions</span><b>{run.n_questions}</b></div>
  <div><span>Judge</span><b>{_e(run.judge_model or '—')}</b></div>
  <div><span>Run date</span><b>{_e(created)}</b></div>
</div>
{notes}
<h2>Overall results</h2>
<p class=muted>n/a means the metric does not apply to this chatbot (for example, retrieval metrics for a bot that returns no passages).</p>
{cards}
{_breakdown("By category", summary.get("by_category", {}))}
{_breakdown("By difficulty", summary.get("by_difficulty", {}), ["simple", "medium", "hard", "unrated"])}
<h2>{_e(qtitle)}</h2>
{qsection}
<footer>Generated {made} by the LLM evaluation framework. Question set file: {_e(run.golden_version or '—')}.</footer>
</main>{script}</body></html>"""


@router.get("/offline/runs/{run_id}/report", response_class=HTMLResponse)
def run_report(run_id: int, questions: Optional[str] = None, print: int = 0, download: int = 0,
               db: Session = Depends(get_db)):
    run = db.query(EvalRun).filter(EvalRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if questions not in (None, "failures", "all", "none"):
        raise HTTPException(status_code=400, detail="questions must be failures, all or none")
    if questions is None:
        questions = "none" if run.golden_split == "test" else "failures"
    results = (db.query(EvalResult).filter(EvalResult.run_id == run_id)
               .order_by(EvalResult.score.asc(), EvalResult.question_id.asc()).all())
    page = build_report(run, results, questions, bool(print))
    headers = {}
    if download:
        name = f"report_{run.chatbot_id}_{run.version}_{run.golden_split}.html".replace(" ", "_")
        headers["Content-Disposition"] = f'attachment; filename="{name}"'
    return HTMLResponse(page, headers=headers)
