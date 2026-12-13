from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseAdapter(ABC):

    @abstractmethod
    async def answer(
        self,
        question: str,
        history: list
    ) -> Dict[str, Any]:
        pass