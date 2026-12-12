"""Question sets and "Evaluate" runs started from the dashboard.

The dashboard lists the question sets from eval_framework/question_sets.yaml and the
chatbots from eval_framework/config.yaml. Pressing Evaluate starts
    python src/offline_eval.py --bot ... --version ... --golden <set file> --split <set id>
inside the eval_framework folder (the same command you can run by hand). That command
asks the questions, has the judge grade them and uploads the run back to this backend.
This module only starts it, follows its progress and reports the new run id.

Settings (backend/.env, optional):
    EVAL_FRAMEWORK_DIR   path of the eval_framework folder (default: ../../eval_framework next to llm-online)
    EVAL_PYTHON          python that runs it (default: the python running this backend)
    MONITORING_BACKEND   this backend's own address (default: http://127.0.0.1:8000)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from datetime import datetime, timezone
from typing import Optional

import yaml
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from .chatbots import registered_configs
from .offline import GoldenProposal, get_db
from .projects import link_run, project_items, project_sets, write_project_file

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

router = APIRouter(tags=["question sets and evaluate"])


def eval_dir() -> str:
    path = os.getenv("EVAL_FRAMEWORK_DIR") or os.path.join(BACKEND_DIR, "..", "..", "eval_framework")
    return os.path.abspath(path)


def _load_yaml(name: str) -> dict:
    path = os.path.join(eval_dir(), name)
    if not os.path.exists(path):
        raise HTTPException(status_code=500, detail=f"{name} not found in {eval_dir()} (set EVAL_FRAMEWORK_DIR in backend/.env)")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_sets(db: Optional[Session] = None) -> dict:
    """Question sets from question_sets.yaml, plus one set per project when db is given."""
    sets = dict(_load_yaml("question_sets.yaml").get("sets") or {})
    if db is not None:
        sets.update(project_sets(db))
    return sets


def config_bots() -> dict:
    """Chatbots from eval_framework/config.yaml."""
    return _load_yaml("config.yaml").get("bots") or {}


def all_bots(db: Session) -> dict:
    """config.yaml chatbots plus the ones registered on the Chatbots page."""
    try:
        bots = dict(config_bots())
    except HTTPException:
        bots = {}
    for k, v in registered_configs(db).items():
        bots.setdefault(k, v)
    return bots


GENERATED_CONFIG = os.path.join(BACKEND_DIR, "eval_config.generated.yaml")


def write_generated_config(db: Session) -> str:
    """Both chatbot lists in one file for offline_eval.py --config. May hold API keys: do not share."""
    with open(GENERATED_CONFIG, "w", encoding="utf-8") as f:
        f.write("# Written by the backend before each Evaluate run. Do not edit or share (may hold API keys).\n")
        yaml.safe_dump({"bots": all_bots(db)}, f, sort_keys=False, allow_unicode=True)
    return GENERATED_CONFIG


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Accepted proposals -> "Added questions" file
# ---------------------------------------------------------------------------

def _proposal_item(p: GoldenProposal) -> dict:
    evidence = [e for e in (json.loads(p.evidence) if p.evidence else []) if isinstance(e, dict)]
    return {
        "id": f"add-{p.id:03d}",
        "question": p.question,
        "history": [],
        "reference_answer": p.reference_answer,
        "difficulty": p.difficulty or "unrated",
        "category": p.category,
        "subcategory": p.subcategory or "single_fact",
        "expected_route": p.expected_route or "retrieve",
        "answerable": bool(p.answerable),
        "evidence": [
            {"source_doc": e.get("source_doc") or "unknown", "location": e.get("location") or "unknown", "text": e.get("text") or ""}
            for e in evidence
        ] if p.answerable else [],
        "split": "custom",
    }


def accepted_items(db: Session) -> list[dict]:
    rows = (db.query(GoldenProposal).filter(GoldenProposal.status.in_(["accepted", "imported"]))
            .order_by(GoldenProposal.id.asc()).all())
    return [_proposal_item(p) for p in rows]


def write_added_file(db: Session, file_rel: str) -> int:
    items = accepted_items(db)
    path = os.path.join(eval_dir(), file_rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return len(items)


# ---------------------------------------------------------------------------
# Question sets
# ---------------------------------------------------------------------------

def _set_items(set_id: str, cfg: dict, db: Session) -> list[dict]:
    if cfg.get("project_id"):
        return project_items(db, cfg["project_id"])
    if cfg.get("from_proposals"):
        return accepted_items(db)
    path = os.path.join(eval_dir(), cfg["file"])
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"file {cfg['file']} not found in eval_framework")
    return _read_jsonl(path)


@router.get("/question-sets")
def list_question_sets(db: Session = Depends(get_db)):
    out = []
    for set_id, cfg in load_sets(db).items():
        info = {"id": set_id, "name": cfg.get("name", set_id), "description": cfg.get("description", ""),
                "private": bool(cfg.get("private")), "file": cfg.get("file"), "from_proposals": bool(cfg.get("from_proposals")),
                "project_id": cfg.get("project_id")}
        try:
            info["count"], info["available"] = len(_set_items(set_id, cfg, db)), True
        except HTTPException as e:
            info["count"], info["available"], info["problem"] = 0, False, e.detail
        out.append(info)
    return out


@router.get("/question-sets/{set_id}/questions")
def list_set_questions(set_id: str, db: Session = Depends(get_db)):
    sets = load_sets(db)
    if set_id not in sets:
        raise HTTPException(status_code=404, detail="Unknown question set")
    return _set_items(set_id, sets[set_id], db)


@router.get("/offline/eval-options")
def eval_options(db: Session = Depends(get_db)):
    """Chatbots (config.yaml and the Chatbots page; names only, never URLs or keys) and the question sets."""
    problem = None
    try:
        bots = [{"id": k, "name": (v or {}).get("display_name") or k, "source": "config"} for k, v in config_bots().items()]
    except HTTPException as e:
        bots, problem = [], e.detail
    known = {b["id"] for b in bots}
    bots += [{"id": k, "name": v.get("display_name") or k, "source": "registered"}
             for k, v in registered_configs(db).items() if k not in known]
    if bots:
        problem = None
    return {"bots": bots, "sets": list_question_sets(db), "problem": problem}


# ---------------------------------------------------------------------------
# Evaluate jobs (kept in memory; the finished run itself is stored in the database)
# ---------------------------------------------------------------------------

class EvaluateIn(BaseModel):
    bot: str = Field(min_length=1)
    version: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._-]+$")
    set_id: str = Field(min_length=1)
    notes: Optional[str] = None
    limit: Optional[int] = Field(default=None, ge=1)
    fake_judge: bool = False
    project_id: Optional[int] = None   # link the finished run to this project


JOBS: dict[int, dict] = {}
_LOCK = threading.Lock()
_NEXT = [1]

ASK_RE = re.compile(r"(\d+)/(\d+) done")
ASK_START_RE = re.compile(r": (\d+) questions, (\d+) already done, (\d+) to ask")
JUDGE_START_RE = re.compile(r"(\d+) answers, (\d+) already judged, (\d+) to judge")
JUDGE_RE = re.compile(r"judged (\d+)/(\d+)")
RUN_RE = re.compile(r"uploaded run (\d+)")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _follow(job: dict, proc: subprocess.Popen):
    for raw in proc.stdout:  # type: ignore[union-attr]
        line = raw.rstrip()
        if not line:
            continue
        with _LOCK:
            job["log"].append(line)
            job["log"] = job["log"][-200:]
            if m := ASK_START_RE.search(line):
                job["stage"], job["done"], job["total"] = "asking", 0, int(m.group(3))
                if job["total"] == 0:
                    job["stage"] = "asked"
            elif m := ASK_RE.search(line):
                job["stage"], job["done"], job["total"] = "asking", int(m.group(1)), int(m.group(2))
            elif m := JUDGE_START_RE.search(line):
                job["stage"], job["done"], job["total"] = "judging", 0, int(m.group(3))
            elif m := JUDGE_RE.search(line):
                job["stage"], job["done"], job["total"] = "judging", int(m.group(1)), int(m.group(2))
            elif m := RUN_RE.search(line):
                job["run_id"] = int(m.group(1))
                job["stage"] = "uploaded"
    code = proc.wait()
    if code == 0 and job.get("run_id") and job.get("project_id"):
        try:
            link_run(job["project_id"], job["run_id"])
        except Exception:  # noqa: BLE001 - the run itself is saved either way
            pass
    with _LOCK:
        job["finished_at"] = _now()
        if code == 0 and job.get("run_id"):
            job["status"] = "done"
        else:
            job["status"] = "failed"
            tail = [l for l in job["log"] if l.strip()][-3:]
            job["error"] = " | ".join(tail) or f"exit code {code}"


@router.post("/offline/evaluate")
def start_evaluation(body: EvaluateIn, db: Session = Depends(get_db)):
    sets = load_sets(db)
    if body.set_id not in sets:
        raise HTTPException(status_code=400, detail="Unknown question set")
    cfg = sets[body.set_id]
    if body.bot not in all_bots(db):
        raise HTTPException(status_code=400, detail=f"Chatbot '{body.bot}' is not in config.yaml or on the Chatbots page")
    project_id = body.project_id or cfg.get("project_id")

    with _LOCK:
        for j in JOBS.values():
            if j["status"] == "running" and (j["bot"], j["version"], j["set_id"]) == (body.bot, body.version, body.set_id):
                raise HTTPException(status_code=409, detail="This chatbot, version and question set is already being evaluated")

    if cfg.get("project_id"):
        if write_project_file(db, cfg["project_id"], eval_dir(), cfg["file"]) == 0:
            raise HTTPException(status_code=400, detail="This project has no questions yet. Add some first, or pick another question set.")
    elif cfg.get("from_proposals"):
        if write_added_file(db, cfg["file"]) == 0:
            raise HTTPException(status_code=400, detail="No accepted questions yet. Accept some proposed questions first.")
    elif not os.path.exists(os.path.join(eval_dir(), cfg["file"])):
        raise HTTPException(status_code=400, detail=f"{cfg['file']} not found in eval_framework")

    python = os.getenv("EVAL_PYTHON") or sys.executable
    backend = os.getenv("MONITORING_BACKEND", "http://127.0.0.1:8000")
    config_path = write_generated_config(db)
    cmd = [python, "-u", os.path.join("src", "offline_eval.py"), "--config", config_path, "--bot", body.bot, "--version", body.version,
           "--golden", cfg["file"], "--split", body.set_id, "--backend", backend]
    if body.notes:
        cmd += ["--notes", body.notes]
    if body.limit:
        cmd += ["--limit", str(body.limit)]
    if body.fake_judge:
        cmd.append("--fake-judge")

    # The judge keys come from eval_framework's own .env, exactly as when you run the command by hand.
    env = {k: v for k, v in os.environ.items() if not k.startswith("AZURE_OPENAI")}
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    try:
        proc = subprocess.Popen(cmd, cwd=eval_dir(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env=env)
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"Could not start the evaluation: {e}")

    with _LOCK:
        job_id = _NEXT[0]
        _NEXT[0] += 1
        job = {"id": job_id, "bot": body.bot, "version": body.version, "set_id": body.set_id,
               "set_name": cfg.get("name", body.set_id), "fake_judge": body.fake_judge, "limit": body.limit, "project_id": project_id,
               "status": "running", "stage": "starting", "done": 0, "total": 0, "run_id": None,
               "error": None, "log": [], "started_at": _now(), "finished_at": None}
        JOBS[job_id] = job
    threading.Thread(target=_follow, args=(job, proc), daemon=True).start()
    return job


@router.get("/offline/jobs")
def list_jobs():
    with _LOCK:
        return sorted((dict(j, log=j["log"][-20:]) for j in JOBS.values()), key=lambda j: -j["id"])


@router.get("/offline/jobs/{job_id}")
def get_job(job_id: int):
    with _LOCK:
        if job_id not in JOBS:
            raise HTTPException(status_code=404, detail="Unknown job (jobs are forgotten when the backend restarts)")
        return dict(JOBS[job_id])
