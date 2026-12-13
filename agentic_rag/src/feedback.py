from datetime import datetime, timezone
import json
from pathlib import Path
import threading

VALID_FEEDBACK = {"like", "dislike", None}
STORAGE_LOCK = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_records(storage_path: Path) -> list[dict]:
    if not storage_path.exists():
        return []
    raw = storage_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError(f"Feedback storage must contain a JSON list: {storage_path}")
    return data


def write_records(storage_path: Path, records: list[dict]) -> None:
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = storage_path.with_suffix(storage_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(storage_path)


def record_answer(
    storage_path: str | Path,
    message_id: str,
    question: str,
    answer: str,
    retrieval_mode: str = "hybrid",
    sources: list[dict] | None = None,
) -> dict:
    """Create or update a persisted entry for a bot answer with initial unrated feedback."""
    if not message_id or not message_id.strip():
        raise ValueError("message_id cannot be empty.")

    path = Path(storage_path)
    now = utc_now_iso()

    with STORAGE_LOCK:
        records = read_records(path)
        for record in records:
            if record.get("message_id") == message_id:
                record["question"] = question
                record["answer"] = answer
                record["retrieval_mode"] = retrieval_mode
                record["sources"] = sources or []
                record["updated_at"] = now
                write_records(path, records)
                return dict(record)

        entry = {
            "message_id": message_id,
            "question": question,
            "answer": answer,
            "retrieval_mode": retrieval_mode,
            "sources": sources or [],
            "feedback": None,
            "created_at": now,
            "updated_at": now,
        }
        records.append(entry)
        write_records(path, records)
        return dict(entry)


def save_feedback(
    storage_path: str | Path,
    message_id: str,
    feedback: str | None,
    question: str | None = None,
    answer: str | None = None,
    retrieval_mode: str | None = None,
    sources: list[dict] | None = None,
) -> dict:
    """Persist user thumbs-up ('like'), thumbs-down ('dislike'), or cleared (None) feedback."""
    if not message_id or not message_id.strip():
        raise ValueError("message_id cannot be empty.")

    normalized = feedback.lower().strip() if isinstance(feedback, str) else feedback
    if normalized not in VALID_FEEDBACK:
        raise ValueError("feedback must be 'like', 'dislike', or null.")

    path = Path(storage_path)
    now = utc_now_iso()

    with STORAGE_LOCK:
        records = read_records(path)
        for record in records:
            if record.get("message_id") == message_id:
                record["feedback"] = normalized
                if question is not None:
                    record["question"] = question
                if answer is not None:
                    record["answer"] = answer
                if retrieval_mode is not None:
                    record["retrieval_mode"] = retrieval_mode
                if sources is not None:
                    record["sources"] = sources
                record["updated_at"] = now
                write_records(path, records)
                return dict(record)

        entry = {
            "message_id": message_id,
            "question": question or "",
            "answer": answer or "",
            "retrieval_mode": retrieval_mode or "hybrid",
            "sources": sources or [],
            "feedback": normalized,
            "created_at": now,
            "updated_at": now,
        }
        records.append(entry)
        write_records(path, records)
        return dict(entry)


def list_feedback(storage_path: str | Path) -> dict:
    """Return all stored answer feedback records and aggregate counts."""
    path = Path(storage_path)
    with STORAGE_LOCK:
        records = read_records(path)

    likes = sum(1 for item in records if item.get("feedback") == "like")
    dislikes = sum(1 for item in records if item.get("feedback") == "dislike")
    unrated = len(records) - likes - dislikes
    return {
        "total": len(records),
        "likes": likes,
        "dislikes": dislikes,
        "unrated": unrated,
        "items": records,
    }
