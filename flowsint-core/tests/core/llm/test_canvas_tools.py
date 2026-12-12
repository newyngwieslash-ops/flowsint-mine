import json

import httpx
import pytest
from mistralai import Mistral
from openai import AsyncOpenAI

from flowsint_core.core.llm.factory import create_llm_provider
from flowsint_core.core.services.canvas_agent import TOOLS


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["openai", "mistral"])
async def test_sdk_transports_round_trip_tool_and_result(provider_name):
    requests = []

    def respond(request: httpx.Request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["tools"] == TOOLS
        if len(requests) == 1:
            assert payload["tool_choice"] == (
                "required" if provider_name == "openai" else "any"
            )
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "abc123def",
                        "type": "function",
                        "function": {
                            "name": "get_canvas_statistics",
                            "arguments": "{}",
                        },
                    }
                ],
            }
        else:
            assert payload["tool_choice"] == "auto"
            assert payload["messages"][-2]["tool_calls"][0]["id"] == "abc123def"
            assert payload["messages"][-1]["tool_call_id"] == "abc123def"
            message = {"role": "assistant", "content": "Three nodes"}
        return httpx.Response(
            200,
            json={
                "id": "canvas-test",
                "object": "chat.completion",
                "created": 1,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if len(requests) == 1 else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "total_tokens": 3,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = create_llm_provider(provider=provider_name, api_key="test")
        provider._client = (
            AsyncOpenAI(api_key="test", http_client=client)
            if provider_name == "openai"
            else Mistral(api_key="test", async_client=client)
        )
        messages = [{"role": "user", "content": "Count the nodes"}]
        call = await provider.tool_turn(messages, TOOLS)
        messages.extend(
            [
                call,
                {
                    "role": "tool",
                    "tool_call_id": "abc123def",
                    "name": "get_canvas_statistics",
                    "content": '{"nodes":3,"relationships":0}',
                },
            ]
        )
        assert (await provider.tool_turn(messages, TOOLS))["content"] == "Three nodes"
        assert len(requests) == 2
