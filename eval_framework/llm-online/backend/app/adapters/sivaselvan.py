import httpx
import time

from .base import BaseAdapter


class SivaselvanAdapter(BaseAdapter):

    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    async def answer(self, question: str, history: list):

        payload = {
            "question": question
        }

        start_time = time.perf_counter()

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                self.endpoint,
                json=payload
            )

        latency = time.perf_counter() - start_time

        response.raise_for_status()

        data = response.json()

        # Convert Sivaselvan's response into our common format
        return {
            "answer": data.get("answer", ""),
            "contexts": data.get("sources", []),
            "route": None,
            "latency_s": latency,
            "tokens": {},
            "trace": []
        }