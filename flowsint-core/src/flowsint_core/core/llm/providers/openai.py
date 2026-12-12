from typing import Any, AsyncIterator, List

from ..types import ChatMessage


class OpenAIProvider:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model

    def _build_messages(self, messages: List[ChatMessage]):
        return [{"role": m.role.value, "content": m.content} for m in messages]

    async def stream(self, messages: List[ChatMessage]) -> AsyncIterator[str]:
        sdk_messages = self._build_messages(messages)

        response = await self._client.chat.completions.create(
            model=self._model, messages=sdk_messages, stream=True
        )

        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

    async def complete(self, messages: List[ChatMessage]) -> str:
        sdk_messages = self._build_messages(messages)

        response = await self._client.chat.completions.create(
            model=self._model, messages=sdk_messages
        )

        return response.choices[0].message.content

    async def tool_turn(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            tools=tools,
            tool_choice="auto" if messages[-1]["role"] == "tool" else "required",
            parallel_tool_calls=False,
        )
        return response.choices[0].message.model_dump(
            mode="json", include={"role", "content", "tool_calls"}, exclude_none=True
        )
