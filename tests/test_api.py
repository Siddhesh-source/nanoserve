"""HTTP and official-client tests for the OpenAI-compatible API."""

import asyncio
import pytest
import torch
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from openai import AsyncOpenAI
from types import SimpleNamespace

from nanoserve.api import InferenceService, create_app
from nanoserve.model import Model


class FakeTokenizer:
    """Deterministic tokenizer with a minimal chat-template surface."""

    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        del tokenize, add_generation_prompt
        return "\n".join(f"{message['role']}: {message['content']}" for message in messages)

    def encode(self, text, add_special_tokens=True):
        del add_special_tokens
        return [1, max(2, len(text) % 7)]

    def decode(self, token_ids, skip_special_tokens=True):
        del skip_special_tokens
        return "".join(f"T{token_id}" for token_id in token_ids)


class FakeCausalLM:
    """Small cache-producing model sufficient for HTTP lifecycle tests."""

    def __init__(self):
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.batch_sizes = []

    def parameters(self):
        return iter((self.weight,))

    def __call__(
        self,
        input_ids,
        attention_mask,
        past_key_values=None,
        use_cache=True,
        position_ids=None,
    ):
        del attention_mask, use_cache, position_ids
        self.batch_sizes.append(input_ids.shape[0])
        past_length = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        total_length = past_length + input_ids.shape[1]
        batch_size = input_ids.shape[0]
        key = torch.ones((batch_size, 1, total_length, 2), dtype=torch.float32)
        value = key + 10
        logits = torch.zeros((batch_size, input_ids.shape[1], 8), dtype=torch.float32)
        logits[:, :, 3] = 1
        return SimpleNamespace(logits=logits, past_key_values=((key, value),))


def make_app(api_key="secret") -> FastAPI:
    config = SimpleNamespace(
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        hidden_size=2,
    )
    model = Model(FakeCausalLM(), FakeTokenizer(), config, device="cpu")
    service = InferenceService(
        model, "fake-model", max_batch_size=2, cache_blocks=16, prefill_budget_tokens=16
    )
    return create_app(service=service, api_key=api_key)


@pytest.mark.asyncio
async def test_official_async_openai_client_receives_chat_completion() -> None:
    app = make_app()
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            client = AsyncOpenAI(
                base_url="http://test/v1",
                api_key="secret",
                http_client=http,
            )
            response = await client.chat.completions.create(
                model="fake-model",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=2,
            )

    assert response.object == "chat.completion"
    assert response.model == "fake-model"
    assert response.choices[0].message.role == "assistant"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.completion_tokens == 2
    assert not app.state.service._requests


@pytest.mark.asyncio
async def test_official_async_openai_client_receives_sse_stream() -> None:
    app = make_app()
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            client = AsyncOpenAI(
                base_url="http://test/v1",
                api_key="secret",
                http_client=http,
            )
            chunks = []
            stream = await client.chat.completions.create(
                model="fake-model",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=2,
                stream=True,
                stream_options={"include_usage": True},
            )
            async for chunk in stream:
                chunks.append(chunk)

    assert chunks[0].choices[0].delta.role == "assistant"
    assert any(chunk.choices and chunk.choices[0].delta.content for chunk in chunks)
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert chunks[-1].usage.completion_tokens == 2
    assert not app.state.service._requests


@pytest.mark.asyncio
async def test_api_rejects_bad_key_and_unknown_model() -> None:
    app = make_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            unauthorized = await client.get("/v1/models")
            unknown = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer secret"},
                json={
                    "model": "missing-model",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

    assert unauthorized.status_code == 401
    assert unauthorized.json()["error"]["type"] == "authentication_error"
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "model_not_found"


@pytest.mark.asyncio
async def test_api_health_and_ready_endpoints() -> None:
    app = make_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            health = await client.get("/health")
            ready = await client.get("/ready")

    assert health.json() == {"status": "ok", "service": "nanoserve"}
    assert ready.json() == {"status": "ready", "model": "fake-model"}


@pytest.mark.asyncio
async def test_concurrent_http_requests_share_a_scheduler_batch() -> None:
    app = make_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            payload = {
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 2,
            }
            first, second = await asyncio.gather(
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer secret"},
                    json=payload,
                ),
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer secret"},
                    json=payload,
                ),
            )

    assert first.status_code == 200
    assert second.status_code == 200
    assert 2 in app.state.service.model.model.batch_sizes
    assert not app.state.service._requests


@pytest.mark.asyncio
async def test_api_rejects_request_larger_than_configured_kv_capacity() -> None:
    app = make_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer secret"},
                json={
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 4096,
                },
            )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_length_exceeded"
