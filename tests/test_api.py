"""HTTP and official-client tests for the OpenAI-compatible API."""

import asyncio
from typing import Optional

import pytest
import torch
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from openai import AsyncOpenAI
from types import SimpleNamespace

from nanoserve.api import (
    APIError,
    ChatMessage,
    InferenceService,
    _StreamEvent,
    _messages_to_tokens,
    create_app,
)
from nanoserve.model import Model


class FakeTokenizer:
    """Deterministic tokenizer with a minimal chat-template surface."""

    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        del tokenize, add_generation_prompt
        return "\n".join(
            f"{message['role']}: {message['content']}" for message in messages
        )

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


def make_app(api_key="secret", namespace_resolver=None) -> FastAPI:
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
    return create_app(
        service=service, api_key=api_key, namespace_resolver=namespace_resolver
    )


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
async def test_chat_user_cannot_select_cache_namespace() -> None:
    """The client-controlled user field cannot cross the cache tenant boundary."""

    app = make_app()
    service = app.state.service
    observed = {}
    original_submit = service.submit

    async def capture_submit(*args, **kwargs):
        observed["namespace"] = kwargs.get("namespace")
        return await original_submit(*args, **kwargs)

    service.submit = capture_submit
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            response = await http.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer secret"},
                json={
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 1,
                    "user": "tenant-a",
                },
            )

    assert response.status_code == 200
    assert observed["namespace"] == "default"


@pytest.mark.asyncio
async def test_trusted_namespace_resolver_selects_cache_namespace() -> None:
    """A deployment-controlled resolver supplies the authenticated tenant identity."""

    app = make_app(namespace_resolver=lambda request: "trusted-tenant")
    service = app.state.service
    observed = {}
    original_submit = service.submit

    async def capture_submit(*args, **kwargs):
        observed["namespace"] = kwargs.get("namespace")
        return await original_submit(*args, **kwargs)

    service.submit = capture_submit
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            response = await http.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer secret"},
                json={
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 1,
                    "user": "attacker-controlled-value",
                },
            )

    assert response.status_code == 200
    assert observed["namespace"] == "trusted-tenant"


@pytest.mark.asyncio
@pytest.mark.parametrize("namespace", ["", "   ", None])
async def test_invalid_trusted_namespace_fails_closed(namespace: Optional[str]) -> None:
    """A broken deployment identity hook must not fall back to client input."""

    app = make_app(namespace_resolver=lambda request: namespace)
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http:
            response = await http.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer secret"},
                json={
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 1,
                    "user": "attacker-controlled-value",
                },
            )

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "server_error"


@pytest.mark.asyncio
async def test_namespace_resolver_failure_returns_service_unavailable() -> None:
    """Identity-provider failures fail closed instead of using a shared cache."""

    def fail_resolver(request: object) -> str:
        raise RuntimeError("identity provider unavailable")

    app = make_app(namespace_resolver=fail_resolver)
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http:
            response = await http.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer secret"},
                json={
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 1,
                },
            )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"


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
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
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
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            health = await client.get("/health")
            ready = await client.get("/ready")

    assert health.json() == {"status": "ok", "service": "nanoserve"}
    assert ready.json() == {"status": "ready", "model": "fake-model"}


@pytest.mark.asyncio
async def test_concurrent_http_requests_share_a_scheduler_batch() -> None:
    app = make_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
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
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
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


@pytest.mark.asyncio
async def test_api_validation_errors_use_openai_error_envelope() -> None:
    """Malformed generation options fail before a request reaches the scheduler."""

    app = make_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer secret"},
                json={
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 2,
                    "max_completion_tokens": 3,
                },
            )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert "must match" in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_api_rejects_unsupported_stop_sequences_before_submission() -> None:
    """Unsupported stop controls are reported as validation errors, not ignored."""

    app = make_app()
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer secret"},
                json={
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stop": ["END"],
                },
            )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert "stop sequences" in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_service_submit_when_stopped_is_explicitly_unavailable() -> None:
    """Direct service callers receive a stable 503 before touching scheduler state."""

    app = make_app()
    service = app.state.service
    with pytest.raises(APIError) as raised:
        await service.submit((1, 2), 1, service.backend.sampler)

    assert raised.value.status_code == 503
    assert service.scheduler.waiting_count == 0
    assert service.scheduler.running_count == 0


@pytest.mark.asyncio
async def test_service_preserves_request_cache_namespace() -> None:
    """Service request state carries the caller-selected cache namespace."""

    service = make_app().state.service
    await service.start()
    state = await service.submit(
        (1, 2), 1, service.backend.sampler, namespace="tenant-a"
    )

    assert state.namespace == "tenant-a"
    service._admit(state)
    assert service.scheduler.get_request(state.request_id)["namespace"] == "tenant-a"
    await service.stop()


@pytest.mark.asyncio
async def test_collect_releases_terminal_request_after_worker_error() -> None:
    """A non-streaming error must not leave terminal request state behind."""

    app = make_app()
    service = app.state.service
    await service.start()
    state = await service.submit((1, 2), 1, service.backend.sampler)
    state.terminal = True
    await state.events.put(
        _StreamEvent(done=True, finish_reason="error", error="backend failed")
    )

    with pytest.raises(APIError, match="backend failed"):
        await service.collect(state)

    assert state.request_id not in service._requests
    await service.stop()


@pytest.mark.asyncio
async def test_cancel_marks_request_for_worker_owned_scheduler_cleanup() -> None:
    """Cancellation only marks state outside the worker and never mutates cache directly."""

    service = make_app().state.service
    await service.start()
    state = await service.submit((1,), 1, service.backend.sampler)

    await service.cancel(state.request_id)

    assert state.cancelled
    assert state.request_id in service._cancel_requested
    await service.stop()


@pytest.mark.asyncio
async def test_publish_worker_error_terminates_all_live_requests() -> None:
    """A worker exception gives every live consumer a terminal error event."""

    service = make_app().state.service
    await service.start()
    first = await service.submit((1,), 1, service.backend.sampler)
    second = await service.submit((2,), 1, service.backend.sampler)

    await service._publish_worker_error("worker failed")

    assert first.terminal and second.terminal
    assert (await first.events.get()).error == "worker failed"
    assert (await second.events.get()).error == "worker failed"
    await service.stop()


@pytest.mark.asyncio
async def test_admit_failure_becomes_terminal_error_event() -> None:
    """Admission errors are observable to the request instead of being dropped."""

    service = make_app().state.service
    await service.start()
    state = await service.submit((1,), 1, service.backend.sampler)

    def fail_submit(*_args, **_kwargs):
        raise RuntimeError("admission failed")

    service.scheduler.submit = fail_submit
    service._admit(state)
    event = await state.events.get()

    assert state.terminal
    assert event.done and event.error == "admission failed"
    await service.stop()


def test_chat_template_failure_is_wrapped_as_api_error() -> None:
    """Tokenizer/template failures have a stable API-facing error type."""

    app = make_app()

    def fail_template(*_args, **_kwargs):
        raise RuntimeError("template failed")

    app.state.service.model.tokenizer.apply_chat_template = fail_template
    with pytest.raises(APIError, match="template failed"):
        _messages_to_tokens(
            app.state.service.model, [ChatMessage(role="user", content="hello")]
        )
