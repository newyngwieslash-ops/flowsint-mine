from typing import Any, AsyncIterator, List, Protocol

from .types import ChatMessage


class LLMProvider(Protocol):
    async def stream(self, messages: List[ChatMessage]) -> AsyncIterator[str]: ...
    async def complete(self, messages: List[ChatMessage]) -> str: ...
    async def tool_turn(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]: ...
