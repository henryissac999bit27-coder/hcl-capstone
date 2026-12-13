"""Projects: a name, the uploaded source documents, and the project's own questions.

A user creates a project, uploads its files (PDF, Word, PowerPoint, text), then either writes
questions for it or picks an existing question set, and presses Evaluate. The project's own
questions behave like any other question set (id "project-<id>"); evaluate_jobs.py writes them to
eval_framework/golden/projects/project_<id>.jsonl before a run. Runs started from a project are
linked to it so the project page can list them.

Files are stored in backend/project_files/<project id>/. Uploads are sent as the raw request body
(POST /projects/{id}/files?filename=report.pdf), so no extra upload library is needed.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Session

from .database import Base
from .offline import CATEGORIES, EvalRun, _run_dict, get_db

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES_DIR = os.path.join(BACKEND_DIR, "project_files")
ALLOWED = {".pdf", ".docx", ".doc", ".pptx", ".ppt", ".txt", ".md", ".csv", ".xlsx", ".html"}
MAX_BYTES = 50 * 1024 * 1024
DIFFICULTIES = {"simple", "medium", "hard", "unrated"}


class Project(Base):
    __tablename__ = "projects"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    chatbot_id = Column(String, nullable=True)   # default chatbot to evaluate (config.yaml or Chatbots page)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ProjectFile(Base):
    __tablename__ = "project_files"
    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    filename = Column(String, nullable=False)
    stored_name = Column(String, nullable=False)
    size_bytes = Column(Integer, nullable=False)
    uploaded_at = Column(DateTime(timezone=True), server_default=func.now())


class ProjectQuestion(Base):
    __tablename__ = "project_questions"
    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    question = Column(Text, nullable=False)
    reference_answer = Column(Text, nullable=False)
    category = Column(String, nullable=False, default="factual")
    subcategory = Column(String, nullable=True)
    difficulty = Column(String, nullable=False, default="unrated")
    answerable = Column(Integer, nullable=False, default=1)
    source_doc = Column(String, nullable=True)
    location = Column(String, nullable=True)
    evidence_text = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ProjectRun(Base):
    __tablename__ = "project_runs"
    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    run_id = Column(Integer, nullable=False, index=True)


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: Optional[str] = None
    chatbot_id: Optional[str] = None


class QuestionIn(BaseModel):
    question: str = Field(min_length=3)
    reference_answer: str = Field(min_length=1)
    category: str = "factual"
    subcategory: Optional[str] = None
    difficulty: str = "unrated"
    answerable: bool = True
    source_doc: Optional[str] = None
    location: Optional[str] = None
    evidence_text: Optional[str] = None


router = APIRouter(tags=["projects"])


def _iso(d):
    return d.isoformat() if d else None


def _get_project(db: Session, project_id: int) -> Project:
    p = db.query(Project).filter(Project.id == project_id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Project not found")
    return p


def project_items(db: Session, project_id: int) -> list[dict]:
    """The project's questions in the question-set (GoldenItem) format."""
    rows = db.query(ProjectQuestion).filter(ProjectQuestion.project_id == project_id).order_by(ProjectQuestion.id.asc()).all()
    out = []
    for q in rows:
        answerable = bool(q.answerable) and q.category != "unanswerable"
        evidence = []
        if answerable and (q.source_doc or q.evidence_text):
            evidence = [{"source_doc": q.source_doc or "unknown", "location": q.location or "unknown", "text": q.evidence_text or ""}]
        out.append({
            "id": f"p{project_id}-{q.id:03d}",
            "question": q.question,
            "history": [],
            "reference_answer": q.reference_answer,
            "difficulty": q.difficulty or "unrated",
            "category": q.category,
            "subcategory": q.subcategory or ("missing_info" if q.category == "unanswerable" else "single_fact"),
            "expected_route": "direct_answer" if q.category in ("safety", "conversation") else "retrieve",
            "answerable": answerable,
            "evidence": evidence,
            "split": "custom",
        })
    return out


def project_sets(db: Session) -> dict:
    """Each project with questions, as a question set (merged into question_sets.yaml's sets)."""
    sets = {}
    for p in db.query(Project).order_by(Project.id.asc()).all():
        sets[f"project-{p.id}"] = {
            "name": f"Project: {p.name}",
            "file": f"golden/projects/project_{p.id}.jsonl",
            "description": p.description or "",
            "project_id": p.id,
        }
    return sets


def write_project_file(db: Session, project_id: int, eval_dir: str, file_rel: str) -> int:
    items = project_items(db, project_id)
    path = os.path.join(eval_dir, file_rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return len(items)


def link_run(project_id: int, run_id: int):
    from .database import SessionLocal
    db = SessionLocal()
    try:
        if not db.query(ProjectRun).filter(ProjectRun.project_id == project_id, ProjectRun.run_id == run_id).first():
            db.add(ProjectRun(project_id=project_id, run_id=run_id))
            db.commit()
    finally:
        db.close()


def _project_dict(db: Session, p: Project) -> dict:
    return {
        "id": p.id, "name": p.name, "description": p.description, "chatbot_id": p.chatbot_id, "created_at": _iso(p.created_at),
        "set_id": f"project-{p.id}",
        "files": db.query(ProjectFile).filter(ProjectFile.project_id == p.id).count(),
        "questions": db.query(ProjectQuestion).filter(ProjectQuestion.project_id == p.id).count(),
        "runs": db.query(ProjectRun).filter(ProjectRun.project_id == p.id).count(),
    }


# ---------------------------------------------------------------------------
# Projects
# ---------------------------------------------------------------------------

@router.get("/projects")
def list_projects(db: Session = Depends(get_db)):
    return [_project_dict(db, p) for p in db.query(Project).order_by(Project.created_at.desc(), Project.id.desc()).all()]


@router.post("/projects")
def create_project(body: ProjectIn, db: Session = Depends(get_db)):
    p = Project(name=body.name.strip(), description=(body.description or "").strip() or None,
                chatbot_id=(body.chatbot_id or "").strip() or None)
    db.add(p)
    db.commit()
    db.refresh(p)
    return _project_dict(db, p)


@router.get("/projects/{project_id}")
def get_project(project_id: int, db: Session = Depends(get_db)):
    return _project_dict(db, _get_project(db, project_id))


@router.patch("/projects/{project_id}")
def update_project(project_id: int, body: ProjectIn, db: Session = Depends(get_db)):
    p = _get_project(db, project_id)
    p.name, p.description = body.name.strip(), (body.description or "").strip() or None
    p.chatbot_id = (body.chatbot_id or "").strip() or None
    db.commit()
    return _project_dict(db, p)


@router.delete("/projects/{project_id}")
def delete_project(project_id: int, db: Session = Depends(get_db)):
    """Deletes the project, its files and questions. Runs stay on the Offline evaluation page."""
    p = _get_project(db, project_id)
    for f in db.query(ProjectFile).filter(ProjectFile.project_id == project_id).all():
        try:
            os.remove(os.path.join(FILES_DIR, str(project_id), f.stored_name))
        except OSError:
            pass
        db.delete(f)
    db.query(ProjectQuestion).filter(ProjectQuestion.project_id == project_id).delete()
    db.query(ProjectRun).filter(ProjectRun.project_id == project_id).delete()
    db.delete(p)
    db.commit()
    return {"deleted": project_id}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _file_dict(f: ProjectFile) -> dict:
    return {"id": f.id, "filename": f.filename, "size_bytes": f.size_bytes, "uploaded_at": _iso(f.uploaded_at)}


@router.get("/projects/{project_id}/files")
def list_files(project_id: int, db: Session = Depends(get_db)):
    _get_project(db, project_id)
    return [_file_dict(f) for f in db.query(ProjectFile).filter(ProjectFile.project_id == project_id).order_by(ProjectFile.id.asc()).all()]


@router.post("/projects/{project_id}/files")
async def upload_file(project_id: int, filename: str, request: Request, db: Session = Depends(get_db)):
    _get_project(db, project_id)
    name = os.path.basename(filename.replace("\\", "/")).strip()
    ext = os.path.splitext(name)[1].lower()
    if not name or ext not in ALLOWED:
        raise HTTPException(status_code=400, detail=f"File type not allowed. Use one of: {', '.join(sorted(ALLOWED))}")
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 50 MB")
    folder = os.path.join(FILES_DIR, str(project_id))
    os.makedirs(folder, exist_ok=True)
    stored = re.sub(r"[^A-Za-z0-9._ ()-]", "_", name)
    base, extension = os.path.splitext(stored)
    n = 1
    while os.path.exists(os.path.join(folder, stored)):
        n += 1
        stored = f"{base} ({n}){extension}"
    with open(os.path.join(folder, stored), "wb") as out:
        out.write(data)
    record = ProjectFile(project_id=project_id, filename=name, stored_name=stored, size_bytes=len(data))
    db.add(record)
    db.commit()
    db.refresh(record)
    return _file_dict(record)


@router.get("/projects/{project_id}/files/{file_id}")
def download_file(project_id: int, file_id: int, db: Session = Depends(get_db)):
    f = db.query(ProjectFile).filter(ProjectFile.id == file_id, ProjectFile.project_id == project_id).first()
    if not f:
        raise HTTPException(status_code=404, detail="File not found")
    path = os.path.join(FILES_DIR, str(project_id), f.stored_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File is missing on disk")
    return FileResponse(path, filename=f.filename)


@router.delete("/projects/{project_id}/files/{file_id}")
def delete_file(project_id: int, file_id: int, db: Session = Depends(get_db)):
    f = db.query(ProjectFile).filter(ProjectFile.id == file_id, ProjectFile.project_id == project_id).first()
    if not f:
        raise HTTPException(status_code=404, detail="File not found")
    try:
        os.remove(os.path.join(FILES_DIR, str(project_id), f.stored_name))
    except OSError:
        pass
    db.delete(f)
    db.commit()
    return {"deleted": file_id}


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

def _question_dict(q: ProjectQuestion) -> dict:
    return {"id": q.id, "question": q.question, "reference_answer": q.reference_answer, "category": q.category,
            "subcategory": q.subcategory, "difficulty": q.difficulty, "answerable": bool(q.answerable),
            "source_doc": q.source_doc, "location": q.location, "evidence_text": q.evidence_text,
            "created_at": _iso(q.created_at)}


def _check_question(body: QuestionIn):
    if body.category not in CATEGORIES:
        raise HTTPException(status_code=400, detail=f"category must be one of {sorted(CATEGORIES)}")
    if body.difficulty not in DIFFICULTIES:
        raise HTTPException(status_code=400, detail=f"difficulty must be one of {sorted(DIFFICULTIES)}")


@router.get("/projects/{project_id}/questions")
def list_questions(project_id: int, db: Session = Depends(get_db)):
    _get_project(db, project_id)
    return [_question_dict(q) for q in db.query(ProjectQuestion).filter(ProjectQuestion.project_id == project_id).order_by(ProjectQuestion.id.asc()).all()]


@router.post("/projects/{project_id}/questions")
def add_question(project_id: int, body: QuestionIn, db: Session = Depends(get_db)):
    _get_project(db, project_id)
    _check_question(body)
    q = ProjectQuestion(project_id=project_id, question=body.question.strip(), reference_answer=body.reference_answer.strip(),
                        category=body.category, subcategory=body.subcategory, difficulty=body.difficulty,
                        answerable=int(body.answerable and body.category != "unanswerable"),
                        source_doc=body.source_doc or None, location=body.location or None,
                        evidence_text=(body.evidence_text or "").strip() or None)
    db.add(q)
    db.commit()
    db.refresh(q)
    return _question_dict(q)


@router.post("/projects/{project_id}/questions/import")
async def import_questions(project_id: int, request: Request, db: Session = Depends(get_db)):
    """Add many questions at once: JSON lines, each with at least question and reference_answer
    (our golden format and Henry's format both work)."""
    _get_project(db, project_id)
    text = (await request.body()).decode("utf-8-sig", errors="replace")
    added, problems = 0, []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            style = str(row.get("style") or "").lower()
            answerable = bool(row.get("answerable", True)) and style != "abstention"
            category = row.get("category") or ("unanswerable" if not answerable else "table" if style == "table" else "factual")
            ev = (row.get("evidence") or [{}])[0] if row.get("evidence") else {}
            body = QuestionIn(question=row["question"], reference_answer=row["reference_answer"], category=category,
                              subcategory=row.get("subcategory") or (style or None), difficulty=row.get("difficulty") or "unrated",
                              answerable=answerable, source_doc=ev.get("source_doc"), location=ev.get("location"),
                              evidence_text=ev.get("text"))
            _check_question(body)
        except Exception as e:  # noqa: BLE001 - report the line and keep going
            problems.append(f"line {n}: {getattr(e, 'detail', None) or e}")
            continue
        db.add(ProjectQuestion(project_id=project_id, question=body.question, reference_answer=body.reference_answer,
                               category=body.category, subcategory=body.subcategory, difficulty=body.difficulty,
                               answerable=int(body.answerable and body.category != "unanswerable"), source_doc=body.source_doc,
                               location=body.location, evidence_text=body.evidence_text))
        added += 1
    db.commit()
    return {"added": added, "problems": problems[:20]}


@router.delete("/projects/{project_id}/questions/{question_id}")
def delete_question(project_id: int, question_id: int, db: Session = Depends(get_db)):
    q = db.query(ProjectQuestion).filter(ProjectQuestion.id == question_id, ProjectQuestion.project_id == project_id).first()
    if not q:
        raise HTTPException(status_code=404, detail="Question not found")
    db.delete(q)
    db.commit()
    return {"deleted": question_id}


# ---------------------------------------------------------------------------
# Runs started from the project
# ---------------------------------------------------------------------------

@router.get("/projects/{project_id}/runs")
def project_runs(project_id: int, db: Session = Depends(get_db)):
    _get_project(db, project_id)
    ids = [r.run_id for r in db.query(ProjectRun).filter(ProjectRun.project_id == project_id).all()]
    runs = db.query(EvalRun).filter(EvalRun.id.in_(ids)).order_by(EvalRun.created_at.desc()).all() if ids else []
    return [_run_dict(r, with_summary=False) for r in runs]
