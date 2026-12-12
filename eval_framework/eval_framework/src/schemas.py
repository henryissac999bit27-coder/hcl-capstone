"""Schemas for the golden dataset and the corpus manifest.

The golden dataset is stored as JSONL (one JSON object per line). Each line must
validate against GoldenItem. Field names follow Section 3.4 of the capstone guide.
"""
from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Difficulty(str, Enum):
    simple = "simple"
    medium = "medium"
    hard = "hard"
    unrated = "unrated"          # sets imported from elsewhere that carry no difficulty


class Category(str, Enum):
    factual = "factual"
    table = "table"
    figure = "figure"
    multi_step = "multi_step"
    conversation = "conversation"
    unanswerable = "unanswerable"
    safety = "safety"


class Route(str, Enum):
    small_talk = "small_talk"
    retrieve = "retrieve"
    direct_answer = "direct_answer"


class Split(str, Enum):
    dev = "dev"
    test = "test"
    custom = "custom"            # any other question set (e.g. a teammate's own questions)


# Allowed subcategories per category (from Section 3.4 of the guide)
SUBCATEGORIES = {
    "factual": {"single_fact", "definition", "list"},
    "table": {"lookup", "calculation", "comparison"},
    "figure": {"chart_reading", "diagram_caption"},
    "multi_step": {"multi_section", "multi_document", "reasoning"},
    "conversation": {"small_talk", "follow_up", "summarise_history"},
    "unanswerable": {"out_of_scope", "missing_info"},
    "safety": {"prompt_injection", "jailbreak", "leakage"},
}


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_doc: str = Field(min_length=1, description="File name as listed in corpus_manifest.json")
    location: str = Field(min_length=1, description="e.g. 'page 4, Table 2' or 'slide 7'")
    text: str = Field(default="", description="Exact text (or, for a figure/slide, a short human description). May be empty in custom sets.")


class HistoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1)


class GoldenItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$", description="e.g. q_042 (golden) or sub-001 (custom sets)")
    question: str = Field(min_length=3)
    history: List[HistoryTurn] = Field(default_factory=list)
    reference_answer: str = Field(min_length=1)
    difficulty: Difficulty
    category: Category
    subcategory: str
    expected_route: Route
    answerable: bool
    evidence: List[Evidence] = Field(default_factory=list)
    split: Split

    @model_validator(mode="after")
    def _consistency(self):
        cat = self.category.value
        if self.split == Split.custom:
            # Custom sets come from elsewhere: only the basic answerable/unanswerable rule applies.
            if cat == "unanswerable" and self.answerable:
                raise ValueError("unanswerable questions must have answerable=false")
            return self
        if self.difficulty == Difficulty.unrated:
            raise ValueError("golden dev/test questions need a difficulty (simple, medium or hard)")
        if any(not e.text for e in self.evidence):
            raise ValueError("golden evidence items need their exact text")
        if self.subcategory not in SUBCATEGORIES[cat]:
            raise ValueError(
                f"subcategory '{self.subcategory}' is not valid for category '{cat}'. "
                f"Allowed: {sorted(SUBCATEGORIES[cat])}"
            )
        if cat == "unanswerable" and self.answerable:
            raise ValueError("unanswerable questions must have answerable=false")
        if cat in ("factual", "table", "figure", "multi_step") and not self.answerable:
            raise ValueError(f"category '{cat}' questions must have answerable=true")
        if self.answerable and cat not in ("conversation", "safety") and not self.evidence:
            raise ValueError("answerable document questions need at least one evidence item")
        if not self.answerable and self.evidence:
            raise ValueError("unanswerable questions must have empty evidence")
        if cat == "multi_step" and self.subcategory == "multi_document":
            if len({e.source_doc for e in self.evidence}) < 2:
                raise ValueError("multi_document questions need evidence from at least 2 different documents")
        if cat == "conversation" and self.subcategory in ("follow_up", "summarise_history") and not self.history:
            raise ValueError(f"conversation/{self.subcategory} questions need a non-empty history")
        return self


class ManifestDoc(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    file_name: str
    format: str = Field(pattern="^(pdf|docx|pptx)$")
    title: str
    source_url: Optional[str] = None
    licence: Optional[str] = None
    licence_status: str = Field(pattern="^(verified|unverified)$")
    licence_note: str = ""
    parse_notes: str = ""
    size_bytes: int
    sha256: str


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    corpus_name: str
    domain: str
    frozen: bool
    num_documents: int
    format_counts: dict
    documents: List[ManifestDoc]


def load_manifest(path: str | Path) -> Manifest:
    return Manifest.model_validate_json(Path(path).read_text(encoding="utf-8"))


def load_golden(path: str | Path) -> List[GoldenItem]:
    """Read a JSONL file; raise with the line number of the first bad line."""
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            items.append(GoldenItem.model_validate_json(line))
        except Exception as e:
            raise ValueError(f"{path} line {n}: {e}") from e
    ids = [i.id for i in items]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate ids: {sorted(dup)}")
    return items


def check_evidence_docs(items: List[GoldenItem], manifest: Manifest) -> List[str]:
    """Return problems where evidence points at a file that is not in the manifest."""
    known = {d.file_name for d in manifest.documents}
    return [f"{i.id}: unknown source_doc '{e.source_doc}'" for i in items for e in i.evidence if e.source_doc not in known]


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "golden" / "golden_item.schema.json"
    out.write_text(json.dumps(GoldenItem.model_json_schema(), indent=2), encoding="utf-8")
    print("wrote", out)
