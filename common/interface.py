"""The common interface every system must follow (Section 3.5 of the project guide).

answer(question, history=None) -> dict with the keys built by make_response().
POST /ask takes AskRequest and returns the same fields. GET /health -> {"status": "ok"}.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str
    history: list[HistoryTurn] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be empty")
        return v


class Context(BaseModel):
    text: str
    source: str
    location: str


class Tokens(BaseModel):
    input: int = 0
    output: int = 0


class AskResponse(BaseModel):
    answer: str
    contexts: list[Context] = Field(default_factory=list)   # [] for systems without retrieval
    route: Optional[str] = None                              # small_talk | retrieve | direct_answer | None
    latency_s: float
    tokens: Tokens                                           # TOTAL over ALL LLM calls of this request
    trace: list = Field(default_factory=list)


def make_response(answer, latency_s, tokens_in=0, tokens_out=0, contexts=None, route=None, trace=None) -> dict:
    return AskResponse(
        answer=answer, contexts=contexts or [], route=route, latency_s=round(float(latency_s), 4),
        tokens=Tokens(input=int(tokens_in), output=int(tokens_out)), trace=trace or [],
    ).model_dump()
