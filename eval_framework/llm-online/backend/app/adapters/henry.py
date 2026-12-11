import httpx
import time

from .base import BaseAdapter


class HenryAdapter(BaseAdapter):

    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    async def answer(self, question: str, history: list):

        payload = {
            "question": question,
            "history": history
        }

        start_time = time.perf_counter()

        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                self.endpoint,
                json=payload
            )

        latency = time.perf_counter() - start_time

        response.raise_for_status()

        data = response.json()

        # Convert Henry's response into our common format
        return {
            "answer": data.get("answer", ""),
            "contexts": data.get("contexts", []),
            # Henry's fine-tuned SLM has no router; it always answers directly.
            "route": data.get("route") or "direct_answer",
            "latency_s": data.get("latency_s", latency),
            "tokens": data.get("tokens", {}),
            "trace": data.get("trace", [])
        }
    
    async def health(self):
        base_url = self.endpoint.rsplit("/", 1)[0]
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                f"{base_url}/health"
        )
            response.raise_for_status()
            return response.json()