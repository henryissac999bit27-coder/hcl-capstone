import os
import time

import httpx

from .base import BaseAdapter

# Siva's retrieval_mode -> our route names
ROUTES = {"hybrid": "retrieve", "smalltalk": "small_talk", "irrelevant": "direct_answer"}


class SivaselvanAdapter(BaseAdapter):
    """Siva's agentic RAG: POST /ask {question, history} -> {answer, sources[{source, passage, text}], retrieval_mode}.

    Login is optional on /ask. If SIVASELVAN_TOKEN is set in .env (the token from his POST /auth/signin),
    it is sent as Authorization: Bearer <token>. His reply has no token counts.
    """

    def __init__(self, endpoint: str, token: str | None = None):
        self.endpoint = endpoint
        self.token = token if token is not None else os.getenv("SIVASELVAN_TOKEN")

    async def answer(self, question: str, history: list):
        payload = {
            "question": question,
            # his API accepts only user/assistant turns with non-empty content
            "history": [
                {"role": h.get("role"), "content": h.get("content")}
                for h in (history or [])
                if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content")
            ],
        }
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}

        start_time = time.perf_counter()
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(self.endpoint, json=payload, headers=headers)
        latency = time.perf_counter() - start_time

        response.raise_for_status()
        data = response.json()

        sources = data.get("sources") or []
        return {
            "answer": data.get("answer", ""),
            "contexts": [s.get("text", "") if isinstance(s, dict) else str(s) for s in sources],
            "route": ROUTES.get(data.get("retrieval_mode"), data.get("retrieval_mode")),
            "latency_s": latency,
            "tokens": {},
            "trace": {"sources": sources, "message_id": data.get("message_id")},
        }

    async def health(self):
        base_url = self.endpoint.rsplit("/", 1)[0]
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{base_url}/health")
            response.raise_for_status()
            return {"status": "ok", "code": response.status_code}
