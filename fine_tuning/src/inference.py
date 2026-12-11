"""answer(question, history) in the common format.
System 1 (base SLM) now; with adapter_path set it becomes system 2 (fine-tuned SLM)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root -> `common`

from common.interface import make_response  # noqa: E402


class Answerer:
    def __init__(self, config_path=None, adapter_path=None, model_name=None, precision=None):
        from common.llm_client import SLMClient
        self.llm = SLMClient(config_path=config_path, adapter_path=adapter_path,
                             model_name=model_name, precision=precision)

    def answer(self, question: str, history=None) -> dict:
        messages = [{"role": h["role"], "content": h["content"]} for h in (history or [])]
        messages.append({"role": "user", "content": question})
        out = self.llm.generate(messages)
        return make_response(answer=out["text"], latency_s=out["latency_s"],
                             tokens_in=out["input_tokens"], tokens_out=out["output_tokens"],
                             contexts=[], route=None, trace=[])
