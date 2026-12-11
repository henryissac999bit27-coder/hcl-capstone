"""Alert rule engine (spec Part 3, alerts.py).

A background job checks the rules in ../alert_rules.yaml every minute for each chatbot,
stores alerts in the `alerts` table and applies a cooldown so the same alert does not
repeat every minute. An alert stays "active" while its condition holds and becomes
"resolved" when the condition clears.
"""
from __future__ import annotations

import asyncio
import os
import statistics
from datetime import datetime, timedelta, timezone
from typing import Optional

import yaml
from fastapi import APIRouter, Depends
from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Session

from .database import Base, SessionLocal
from .models import RequestLog

RULES_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "alert_rules.yaml")


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    rule_id = Column(String, nullable=False, index=True)
    rule_name = Column(String, nullable=False)
    severity = Column(String, nullable=False)
    chatbot_name = Column(String, nullable=False, index=True)
    message = Column(Text, nullable=False)           # what was measured, in words
    value = Column(Float, nullable=True)
    threshold = Column(Float, nullable=True)
    status = Column(String, nullable=False, default="active")   # active | resolved
    fired_at = Column(DateTime, nullable=False)
    last_seen_at = Column(DateTime, nullable=False)
    resolved_at = Column(DateTime, nullable=True)


def utcnow() -> datetime:
    # SQLite stores created_at as naive UTC, so compare with naive UTC
    return datetime.now(timezone.utc).replace(tzinfo=None)


def load_rules() -> dict:
    with open(RULES_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _p95(values):
    values = sorted(values)
    return values[min(len(values) - 1, max(0, int(0.95 * len(values) + 0.999) - 1))] if values else None


def _mean(values):
    return sum(values) / len(values) if values else None


def _in(rows, start, end):
    return [r for r in rows if r.created_at is not None and start <= r.created_at < end]


# Each check returns (fired: bool, value, message) or None when there is not enough data.

def check_slow(rule, rows, now):
    window = _in(rows, now - timedelta(minutes=rule["window_minutes"]), now)
    lat = [r.latency_s for r in window if r.latency_s is not None]
    if len(lat) < rule["min_samples"]:
        return None
    p95 = _p95(lat)
    return p95 > rule["threshold"], p95, f"p95 latency {p95:.2f}s over {len(lat)} requests (limit {rule['threshold']}s)"


def check_errors(rule, rows, now):
    window = _in(rows, now - timedelta(minutes=rule["window_minutes"]), now)
    if len(window) < rule["min_samples"]:
        return None
    failed = sum(1 for r in window if r.status == "failed")
    share = failed / len(window)
    return share > rule["threshold"], share, f"{failed} of {len(window)} requests failed ({share:.1%}, limit {rule['threshold']:.0%})"


def check_unhappy(rule, rows, now):
    window = _in(rows, now - timedelta(minutes=rule["window_minutes"]), now)
    votes = [r for r in window if r.feedback_rating in ("up", "down")]
    if len(votes) < rule["min_samples"]:
        return None
    down = sum(1 for r in votes if r.feedback_rating == "down")
    share = down / len(votes)
    return share > rule["threshold"], share, f"{down} of {len(votes)} votes were thumbs-down ({share:.1%}, limit {rule['threshold']:.0%})"


def check_quality(rule, rows, now):
    field = rule.get("score_field", "groundedness")
    win = timedelta(minutes=rule["window_minutes"])
    cur = [getattr(r, field) for r in _in(rows, now - win, now) if getattr(r, field) is not None]
    prev = [getattr(r, field) for r in _in(rows, now - 2 * win, now - win) if getattr(r, field) is not None]
    if len(cur) < rule["min_samples"] or len(prev) < rule["min_samples"]:
        return None
    c, p = _mean(cur), _mean(prev)
    if not p:
        return None
    drop = (p - c) / p
    return drop > rule["threshold"], drop, f"average {field} fell from {p:.2f} to {c:.2f} ({drop:.1%} drop, limit {rule['threshold']:.0%})"


def check_spike(rule, rows, now):
    win = timedelta(minutes=rule["window_minutes"])
    current = _in(rows, now - win, now)
    if len(current) < rule["min_samples"]:
        return None
    base_start = now - win - timedelta(hours=rule.get("baseline_hours", 24))
    baseline = _in(rows, base_start, now - win)
    windows_in_baseline = (rule.get("baseline_hours", 24) * 60) / rule["window_minutes"]
    if not baseline:
        return None
    tok = lambda rs: sum((r.input_tokens or 0) + (r.output_tokens or 0) for r in rs)
    usual_req = len(baseline) / windows_in_baseline
    usual_tok = tok(baseline) / windows_in_baseline
    req_ratio = len(current) / usual_req if usual_req else 0
    tok_ratio = tok(current) / usual_tok if usual_tok else 0
    ratio = max(req_ratio, tok_ratio)
    what = "tokens" if tok_ratio >= req_ratio else "requests"
    return ratio > rule["threshold"], ratio, f"{what} are {ratio:.1f}x the usual level (limit {rule['threshold']}x)"


def check_attacks(rule, rows, now):
    window = _in(rows, now - timedelta(minutes=rule["window_minutes"]), now)
    if len(window) < rule["min_samples"]:
        return None
    n = sum(1 for r in window if r.suspicious_input)
    return n > rule["threshold"], float(n), f"{n} suspicious inputs in the last {rule['window_minutes']} min (limit {rule['threshold']})"


def check_anomaly(rule, rows, now):
    win = timedelta(minutes=rule["window_minutes"])
    current = [r.latency_s for r in _in(rows, now - win, now) if r.latency_s is not None]
    base = [r.latency_s for r in _in(rows, now - win - timedelta(hours=rule.get("baseline_hours", 24)), now - win)
            if r.latency_s is not None]
    if len(base) < rule["min_samples"] or not current:
        return None
    mean, sd = statistics.mean(base), statistics.pstdev(base)
    if sd == 0:
        return None
    z = (statistics.mean(current) - mean) / sd
    return z > rule["threshold"], z, f"average latency is {z:.1f} standard deviations above the baseline (limit {rule['threshold']})"


CHECKS = {
    "slow-responses": check_slow,
    "error-burst": check_errors,
    "unhappy-users": check_unhappy,
    "quality-drop": check_quality,
    "usage-spike": check_spike,
    "attack-attempts": check_attacks,
    "statistical-anomaly": check_anomaly,
}


def run_checks(db: Session) -> dict:
    """Check every enabled rule for every chatbot with recent traffic. Returns a short summary."""
    config = load_rules()
    rules = config.get("rules", {})
    now = utcnow()
    rows = db.query(RequestLog).filter(RequestLog.created_at >= now - timedelta(hours=50)).all()
    bots = sorted({r.chatbot_name for r in rows})
    fired, resolved = [], []

    for bot in bots:
        bot_rows = [r for r in rows if r.chatbot_name == bot]
        for rule_id, rule in rules.items():
            check = CHECKS.get(rule_id)
            if not check or not rule.get("enabled", True):
                continue
            result = check(rule, bot_rows, now)
            active = db.query(Alert).filter(Alert.rule_id == rule_id, Alert.chatbot_name == bot,
                                            Alert.status == "active").first()
            if result and result[0]:
                _, value, message = result
                if active:                              # still firing: refresh, no new alert
                    active.last_seen_at, active.value, active.message = now, value, message
                    continue
                last = (db.query(Alert).filter(Alert.rule_id == rule_id, Alert.chatbot_name == bot)
                        .order_by(Alert.fired_at.desc()).first())
                if last and now - last.fired_at < timedelta(minutes=rule.get("cooldown_minutes", 30)):
                    continue                            # cooldown
                db.add(Alert(rule_id=rule_id, rule_name=rule.get("name", rule_id), severity=rule.get("severity", "Warning"),
                             chatbot_name=bot, message=message, value=value, threshold=rule.get("threshold"),
                             status="active", fired_at=now, last_seen_at=now))
                fired.append(f"{rule_id}:{bot}")
                print(f"ALERT [{rule.get('severity')}] {rule.get('name')} ({bot}): {message}")
            elif active:                                # condition cleared (or not enough data any more)
                active.status, active.resolved_at = "resolved", now
                resolved.append(f"{rule_id}:{bot}")

    db.commit()
    return {"checked_at": now.isoformat(), "chatbots": bots, "fired": fired, "resolved": resolved}


async def alert_loop():
    """Started from main.py on startup."""
    while True:
        interval = 60
        db = SessionLocal()
        try:
            interval = int(load_rules().get("check_interval_seconds", 60))
            await asyncio.to_thread(run_checks, db)
        except Exception as e:
            db.rollback()
            print("Alert check failed:", e)
        finally:
            db.close()
        await asyncio.sleep(interval)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

router = APIRouter(tags=["alerts"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _alert_dict(a: Alert) -> dict:
    iso = lambda d: d.isoformat() + "Z" if d else None
    return {
        "id": a.id, "rule_id": a.rule_id, "rule_name": a.rule_name, "severity": a.severity,
        "chatbot_name": a.chatbot_name, "message": a.message, "value": a.value, "threshold": a.threshold,
        "status": a.status, "fired_at": iso(a.fired_at), "last_seen_at": iso(a.last_seen_at),
        "resolved_at": iso(a.resolved_at),
    }


@router.get("/alerts")
def list_alerts(status: Optional[str] = None, chatbot_name: Optional[str] = None, limit: int = 100,
                db: Session = Depends(get_db)):
    query = db.query(Alert)
    if status:
        query = query.filter(Alert.status == status)
    if chatbot_name:
        query = query.filter(Alert.chatbot_name == chatbot_name)
    return [_alert_dict(a) for a in query.order_by(Alert.fired_at.desc()).limit(limit).all()]


@router.get("/alert-rules")
def get_alert_rules():
    return load_rules()


@router.post("/alerts/check")
def check_now(db: Session = Depends(get_db)):
    """Run the checks immediately (handy for testing)."""
    return run_checks(db)
