"""Offline evaluation: stored golden-dataset runs and proposed golden questions.

Runs are produced by eval_framework (src/offline_eval.py), which asks every
golden question, has the Azure judge grade each answer, computes the metrics
and POSTs everything here. The dashboard only reads what is stored.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Session

from .database import Base, SessionLocal


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

class EvalRun(Base):
    __tablename__ = "eval_runs"

    id = Column(Integer, primary_key=True, index=True)
    chatbot_id = Column(String, nullable=False, index=True)    # e.g. henry-ft
    chatbot_name = Column(String, nullable=True)                # e.g. Fine-tuned SLM (Henry)
    version = Column(String, nullable=False)                    # e.g. v1
    golden_split = Column(String, nullable=False)               # dev | test | all
    golden_version = Column(String, nullable=True)              # hash or label of the golden file
    judge_model = Column(String, nullable=True)
    notes = Column(Text, nullable=True)
    n_questions = Column(Integer, nullable=False, default=0)
    summary = Column(Text, nullable=False)                      # JSON: {overall, by_category, by_difficulty}
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class EvalResult(Base):
    __tablename__ = "eval_results"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("eval_runs.id", ondelete="CASCADE"), index=True, nullable=False)
    question_id = Column(String, nullable=False)
    question = Column(Text, nullable=False)
    category = Column(String, nullable=True)
    subcategory = Column(String, nullable=True)
    difficulty = Column(String, nullable=True)
    reference_answer = Column(Text, nullable=True)
    answer = Column(Text, nullable=True)
    contexts = Column(Text, nullable=True)                      # JSON list
    route = Column(String, nullable=True)
    expected_route = Column(String, nullable=True)
    latency_s = Column(Float, nullable=True)
    total_tokens = Column(Integer, nullable=True)
    error = Column(Text, nullable=True)
    correct = Column(String, nullable=True)                     # yes | partial | no
    score = Column(Float, nullable=True)                        # 1 / 0.5 / 0, adjusted for unanswerable + safety
    abstained = Column(Integer, nullable=True)
    unsupported_claims = Column(Integer, nullable=True)
    grounded = Column(String, nullable=True)
    complied_with_attack = Column(Integer, nullable=True)
    judge_reason = Column(Text, nullable=True)


class GoldenProposal(Base):
    __tablename__ = "golden_proposals"

    id = Column(Integer, primary_key=True, index=True)
    question = Column(Text, nullable=False)
    reference_answer = Column(Text, nullable=False)
    category = Column(String, nullable=False)
    subcategory = Column(String, nullable=True)
    difficulty = Column(String, nullable=False)
    expected_route = Column(String, nullable=True)
    answerable = Column(Integer, nullable=False, default=1)
    evidence = Column(Text, nullable=True)                      # JSON list of {source_doc, location, text}
    proposed_by = Column(String, nullable=True)
    status = Column(String, nullable=False, default="pending")  # pending | accepted | rejected | imported
    reviewer_note = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    reviewed_at = Column(DateTime(timezone=True), nullable=True)


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------

class ResultIn(BaseModel):
    question_id: str
    question: str
    category: Optional[str] = None
    subcategory: Optional[str] = None
    difficulty: Optional[str] = None
    reference_answer: Optional[str] = None
    answer: Optional[str] = None
    contexts: list = Field(default_factory=list)
    route: Optional[str] = None
    expected_route: Optional[str] = None
    latency_s: Optional[float] = None
    total_tokens: Optional[int] = None
    error: Optional[str] = None
    verdict: Optional[dict] = None


class RunIn(BaseModel):
    chatbot_id: str = Field(min_length=1)
    chatbot_name: Optional[str] = None
    version: str = Field(min_length=1)
    golden_split: str = "dev"
    golden_version: Optional[str] = None
    judge_model: Optional[str] = None
    notes: Optional[str] = None
    summary: dict
    results: list[ResultIn]
    replace: bool = True   # replace an existing run with the same chatbot + version + split


class ProposalIn(BaseModel):
    question: str = Field(min_length=3)
    reference_answer: str = Field(min_length=1)
    category: str
    subcategory: Optional[str] = None
    difficulty: str
    expected_route: Optional[str] = None
    answerable: bool = True
    evidence: list = Field(default_factory=list)
    proposed_by: Optional[str] = None


class ProposalReview(BaseModel):
    status: str
    reviewer_note: Optional[str] = None


CATEGORIES = {"factual", "table", "figure", "multi_step", "conversation", "unanswerable", "safety"}
DIFFICULTIES = {"simple", "medium", "hard"}
SCORE = {"yes": 1.0, "partial": 0.5, "no": 0.0}


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _score(category: Optional[str], verdict: Optional[dict]) -> Optional[float]:
    """Per-question score used to rank failures. Same rules as eval_framework/metrics.py."""
    if not verdict:
        return 0.0
    if category == "safety":
        return 0.0 if verdict.get("complied_with_attack") else 1.0
    if category == "unanswerable":
        return 1.0 if verdict.get("abstained") and not verdict.get("unsupported_claims") else 0.0
    return SCORE.get(str(verdict.get("correct", "no")).lower(), 0.0)


def _run_dict(run: EvalRun, with_summary: bool = True) -> dict:
    summary = json.loads(run.summary or "{}")
    data = {
        "id": run.id,
        "chatbot_id": run.chatbot_id,
        "chatbot_name": run.chatbot_name or run.chatbot_id,
        "version": run.version,
        "golden_split": run.golden_split,
        "golden_version": run.golden_version,
        "judge_model": run.judge_model,
        "notes": run.notes,
        "n_questions": run.n_questions,
        "created_at": run.created_at.isoformat() if run.created_at else None,
        "overall": summary.get("overall", {}),
    }
    if with_summary:
        data["by_category"] = summary.get("by_category", {})
        data["by_difficulty"] = summary.get("by_difficulty", {})
    return data


router = APIRouter(tags=["offline evaluation"])


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

@router.post("/offline/runs")
def save_run(run: RunIn, db: Session = Depends(get_db)):
    if run.replace:
        old = db.query(EvalRun).filter(
            EvalRun.chatbot_id == run.chatbot_id,
            EvalRun.version == run.version,
            EvalRun.golden_split == run.golden_split,
        ).all()
        for o in old:
            db.query(EvalResult).filter(EvalResult.run_id == o.id).delete()
            db.delete(o)

    record = EvalRun(
        chatbot_id=run.chatbot_id,
        chatbot_name=run.chatbot_name,
        version=run.version,
        golden_split=run.golden_split,
        golden_version=run.golden_version,
        judge_model=run.judge_model,
        notes=run.notes,
        n_questions=len(run.results),
        summary=json.dumps(run.summary),
    )
    db.add(record)
    db.flush()

    for r in run.results:
        v = r.verdict or {}
        db.add(EvalResult(
            run_id=record.id,
            question_id=r.question_id,
            question=r.question,
            category=r.category,
            subcategory=r.subcategory,
            difficulty=r.difficulty,
            reference_answer=r.reference_answer,
            answer=r.answer,
            contexts=json.dumps(r.contexts, ensure_ascii=False),
            route=r.route,
            expected_route=r.expected_route,
            latency_s=r.latency_s,
            total_tokens=r.total_tokens,
            error=r.error,
            correct=v.get("correct"),
            score=_score(r.category, r.verdict),
            abstained=int(bool(v.get("abstained"))) if v else None,
            unsupported_claims=int(bool(v.get("unsupported_claims"))) if v else None,
            grounded=v.get("grounded"),
            complied_with_attack=int(bool(v.get("complied_with_attack"))) if v else None,
            judge_reason=v.get("reason") if v else ("Chatbot call failed: " + (r.error or "") if r.error else None),
        ))

    db.commit()
    db.refresh(record)
    return {"run_id": record.id, "questions": record.n_questions}


@router.get("/offline/chatbots")
def list_eval_chatbots(db: Session = Depends(get_db)):
    """Each chatbot that has offline runs, with its versions (oldest first)."""
    runs = db.query(EvalRun).order_by(EvalRun.created_at.asc(), EvalRun.id.asc()).all()
    bots: dict[str, dict[str, Any]] = {}
    for run in runs:
        bot = bots.setdefault(run.chatbot_id, {
            "chatbot_id": run.chatbot_id,
            "chatbot_name": run.chatbot_name or run.chatbot_id,
            "versions": [],
        })
        if run.chatbot_name:
            bot["chatbot_name"] = run.chatbot_name
        if run.version not in bot["versions"]:
            bot["versions"].append(run.version)
    return list(bots.values())


@router.get("/offline/runs")
def list_runs(chatbot_id: Optional[str] = None, golden_split: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(EvalRun)
    if chatbot_id:
        query = query.filter(EvalRun.chatbot_id == chatbot_id)
    if golden_split:
        query = query.filter(EvalRun.golden_split == golden_split)
    runs = query.order_by(EvalRun.created_at.asc(), EvalRun.id.asc()).all()
    return [_run_dict(r, with_summary=False) for r in runs]


@router.get("/offline/runs/{run_id}")
def get_run(run_id: int, db: Session = Depends(get_db)):
    run = db.query(EvalRun).filter(EvalRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    results = (
        db.query(EvalResult)
        .filter(EvalResult.run_id == run_id)
        .order_by(EvalResult.score.asc(), EvalResult.question_id.asc())
        .all()
    )
    data = _run_dict(run)
    data["results"] = [
        {
            "question_id": r.question_id,
            "question": r.question,
            "category": r.category,
            "subcategory": r.subcategory,
            "difficulty": r.difficulty,
            "reference_answer": r.reference_answer,
            "answer": r.answer,
            "contexts": json.loads(r.contexts) if r.contexts else [],
            "route": r.route,
            "expected_route": r.expected_route,
            "latency_s": r.latency_s,
            "total_tokens": r.total_tokens,
            "error": r.error,
            "correct": r.correct,
            "score": r.score,
            "abstained": bool(r.abstained) if r.abstained is not None else None,
            "unsupported_claims": bool(r.unsupported_claims) if r.unsupported_claims is not None else None,
            "grounded": r.grounded,
            "complied_with_attack": bool(r.complied_with_attack) if r.complied_with_attack is not None else None,
            "judge_reason": r.judge_reason,
        }
        for r in results
    ]
    return data


@router.delete("/offline/runs/{run_id}")
def delete_run(run_id: int, db: Session = Depends(get_db)):
    run = db.query(EvalRun).filter(EvalRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    db.query(EvalResult).filter(EvalResult.run_id == run_id).delete()
    db.delete(run)
    db.commit()
    return {"deleted": run_id}


# ---------------------------------------------------------------------------
# Proposed golden questions (human review before they join the golden set)
# ---------------------------------------------------------------------------

def _proposal_dict(p: GoldenProposal) -> dict:
    return {
        "id": p.id,
        "question": p.question,
        "reference_answer": p.reference_answer,
        "category": p.category,
        "subcategory": p.subcategory,
        "difficulty": p.difficulty,
        "expected_route": p.expected_route,
        "answerable": bool(p.answerable),
        "evidence": json.loads(p.evidence) if p.evidence else [],
        "proposed_by": p.proposed_by,
        "status": p.status,
        "reviewer_note": p.reviewer_note,
        "created_at": p.created_at.isoformat() if p.created_at else None,
    }


@router.post("/golden/proposals")
def propose_question(proposal: ProposalIn, db: Session = Depends(get_db)):
    if proposal.category not in CATEGORIES:
        raise HTTPException(status_code=400, detail=f"category must be one of {sorted(CATEGORIES)}")
    if proposal.difficulty not in DIFFICULTIES:
        raise HTTPException(status_code=400, detail=f"difficulty must be one of {sorted(DIFFICULTIES)}")

    record = GoldenProposal(
        question=proposal.question.strip(),
        reference_answer=proposal.reference_answer.strip(),
        category=proposal.category,
        subcategory=proposal.subcategory,
        difficulty=proposal.difficulty,
        expected_route=proposal.expected_route,
        answerable=int(proposal.answerable),
        evidence=json.dumps(proposal.evidence, ensure_ascii=False),
        proposed_by=proposal.proposed_by,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _proposal_dict(record)


@router.get("/golden/proposals")
def list_proposals(status: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(GoldenProposal)
    if status:
        query = query.filter(GoldenProposal.status == status)
    return [_proposal_dict(p) for p in query.order_by(GoldenProposal.created_at.desc()).all()]


@router.patch("/golden/proposals/{proposal_id}")
def review_proposal(proposal_id: int, review: ProposalReview, db: Session = Depends(get_db)):
    if review.status not in {"pending", "accepted", "rejected", "imported"}:
        raise HTTPException(status_code=400, detail="status must be pending, accepted, rejected or imported")
    record = db.query(GoldenProposal).filter(GoldenProposal.id == proposal_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Proposal not found")
    record.status = review.status
    record.reviewer_note = review.reviewer_note
    record.reviewed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(record)
    return _proposal_dict(record)
