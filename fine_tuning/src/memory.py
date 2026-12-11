"""Chat memory limit: keep only the last N question/answer exchanges that are sent to the model with a new question.

The server is stateless (the chat page, or Priya's framework, sends the earlier turns in `history` with every request),
so "memory" = which earlier turns we pass on. Two limits, because both the 4 GB GPU and the adapter's training length (2048 tokens)
are small:
  MEMORY_TURNS       how many exchanges (question + answer pairs) to keep        default 10
  MEMORY_MAX_CHARS   total characters of kept history (about 4 characters = 1 token)  default 6000 (about 1500 tokens)
Oldest exchanges are dropped first. The newest exchange is always kept unless it alone is over the character limit.
Set MEMORY_TURNS=0 to switch memory off (every question is answered on its own).
"""
from __future__ import annotations

import os

MAX_MESSAGE_CHARS = 2000      # one very long message is cut, so a single turn cannot fill the whole budget


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def trim_history(history, max_pairs: int | None = None, max_chars: int | None = None) -> list[dict]:
    """history: [{"role": "user"|"assistant", "content": str}, ...] oldest first. Returns a trimmed copy."""
    max_pairs = _env_int("MEMORY_TURNS", 10) if max_pairs is None else max_pairs
    max_chars = _env_int("MEMORY_MAX_CHARS", 6000) if max_chars is None else max_chars
    if max_pairs <= 0 or not history:
        return []

    msgs = [{"role": h["role"], "content": str(h["content"])[:MAX_MESSAGE_CHARS]} for h in history
            if h.get("role") in ("user", "assistant") and str(h.get("content", "")).strip()]
    msgs = msgs[-2 * max_pairs:]
    while msgs and msgs[0]["role"] != "user":          # never start in the middle of an exchange
        msgs.pop(0)
    while msgs and sum(len(m["content"]) for m in msgs) > max_chars:
        msgs.pop(0)                                      # drop the oldest message, then re-align to a "user" start
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
    return msgs
