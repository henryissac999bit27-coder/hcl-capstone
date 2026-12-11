"""Final step: chat-format JSONL + train/validation split BY CHUNK (or section / document), never by pair.

Writes (version tag from config `dataset.version`):
  data/datasets/<version>_train.jsonl        {"messages": [system, user, assistant]}   <- feed this to trl
  data/datasets/<version>_val.jsonl
  data/datasets/<version>_train_meta.jsonl   same order: id, chunk_id, source_doc, style, abstain
  data/datasets/<version>_val_meta.jsonl
  data/datasets/<version>_stats.json
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .utils import stable_int, write_jsonl


def group_key(row: dict, split_by: str) -> str:
    if split_by == "document":
        return row["source_doc"]
    if split_by == "section":
        return f"{row['source_doc']}|{row.get('section_path') or row['location']}"
    return row["chunk_id"]


def to_chat_example(row: dict, system_prompt: str) -> dict:
    return {"messages": [{"role": "system", "content": system_prompt.strip()},
                         {"role": "user", "content": row["question"]},
                         {"role": "assistant", "content": row["answer"]}]}


def split_rows(rows: list, split_by: str, val_fraction: float, seed: int):
    if val_fraction <= 0:                                  # val_fraction 0 = NO validation split: every pair is used for training
        return list(rows), []
    groups = sorted({group_key(r, split_by) for r in rows})
    val_groups = {g for g in groups if stable_int(f"{seed}:{g}") % 10000 < val_fraction * 10000}
    if not val_groups and len(groups) > 1:               # tiny datasets: make sure validation is not empty
        val_groups = {min(groups, key=lambda g: stable_int(f"{seed}:{g}"))}
    train = [r for r in rows if group_key(r, split_by) not in val_groups]
    val = [r for r in rows if group_key(r, split_by) in val_groups]
    return train, val


def build_dataset(rows: list, system_prompt: str, dcfg: dict, out_dir, extra_meta: dict | None = None) -> dict:
    out_dir = Path(out_dir)
    ver = dcfg.get("version", "v1")
    rows = [{**r, "id": f"{ver}-{i:05d}"} for i, r in enumerate(rows)]
    train, val = split_rows(rows, dcfg.get("split_by", "chunk"), dcfg.get("val_fraction", 0.1), dcfg.get("seed", 42))
    for name, part in (("train", train), ("val", val)):
        if name == "val" and not part:
            for stale in (out_dir / f"{ver}_val.jsonl", out_dir / f"{ver}_val_meta.jsonl"):
                stale.unlink(missing_ok=True)
            continue
        write_jsonl(out_dir / f"{ver}_{name}.jsonl", [to_chat_example(r, system_prompt) for r in part])
        write_jsonl(out_dir / f"{ver}_{name}_meta.jsonl",
                    [{k: r.get(k) for k in ("id", "chunk_id", "source_doc", "style", "abstain")} for r in part])

    def summary(part):
        return {"pairs": len(part), "abstention": sum(1 for r in part if r.get("abstain")),
                "chunks": len({r["chunk_id"] for r in part}), "documents": len({r["source_doc"] for r in part})}

    stats = {"version": ver, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "split_by": dcfg.get("split_by", "chunk"), "val_fraction": dcfg.get("val_fraction", 0.1),
             "seed": dcfg.get("seed", 42), "total": summary(rows), "train": summary(train), "val": summary(val),
             "abstention_share_pct": round(100 * sum(1 for r in rows if r.get("abstain")) / max(len(rows), 1), 1),
             "per_document": dict(Counter(r["source_doc"] for r in rows)),
             "per_style": dict(Counter(r["style"] for r in rows)),
             "avg_question_chars": round(sum(len(r["question"]) for r in rows) / max(len(rows), 1), 1),
             "avg_answer_chars": round(sum(len(r["answer"]) for r in rows) / max(len(rows), 1), 1),
             "generator_models": sorted({r.get("generator_model", "") for r in rows}),
             **(extra_meta or {})}
    (out_dir / f"{ver}_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats
