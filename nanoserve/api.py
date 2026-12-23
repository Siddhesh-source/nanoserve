"""OpenAI-compatible HTTP serving for NanoServe."""

import argparse
import asyncio
import json
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple, cast

import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .cache import KVCacheConfig, PagedKVCache
from .engine import PrefillDecodeScheduler, RequestPhase
from .engine import HuggingFaceBackend
from .model import Model, load_model
from .sampling import Sampler

NamespaceResolver = Callable[[Request], str]


class APIError(Exception):
    """An error rendered using the OpenAI error envelope."""

    def __init__(
        self, message: str, status_code: int = 400, code: str = "invalid_request_error"
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class ChatMessage(BaseModel):
    """One chat message accepted by the completion endpoint."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1)
    content: str = Field(min_length=1)


class StreamOptions(BaseModel):
    """Streaming options supported by the OpenAI client."""

    model_config = ConfigDict(extra="forbid")

    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    model: str = Field(min_length=1)
    messages: List[ChatMessage] = Field(min_length=1)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=4096)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    n: int = Field(default=1, ge=1, le=1)
    user: Optional[str] = None
    stop: Optional[str | List[str]] = None

    @model_validator(mode="after")
    def validate_generation_options(self) -> "ChatCompletionRequest":
        if (
            self.max_tokens is not None
            and self.max_completion_tokens is not None
            and self.max_tokens != self.max_completion_tokens
        ):
            raise ValueError(
                "max_tokens and max_completion_tokens must match when both are set"
            )
        if self.stop is not None:
            raise ValueError("stop sequences are not supported yet")
        return self

    @property
    def generation_limit(self) -> int:
        """Return the requested output limit, with the service default applied later."""

        return self.max_completion_tokens or self.max_tokens or 32


@dataclass
class _StreamEvent:
    """Internal event delivered from the scheduler worker to one HTTP request."""

    text: str = ""
    token_id: Optional[int] = None
    done: bool = False
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, int]] = None
    error: Optional[str] = None


@dataclass
class _RequestState:
    """State shared by the API endpoint and scheduler worker."""

    request_id: str
    model_name: str
    prompt_tokens: Tuple[int, ...]
    max_tokens: int
    namespace: str
    sampler: Sampler
    events: asyncio.Queue[_StreamEvent]
    emitted_tokens: int = 0
    completion_tokens: int = 0
    terminal: bool = False
    cancelled: bool = False
    consumer_done: bool = False


class InferenceService:
    """Bridge asynchronous HTTP requests to the synchronous inference scheduler."""

    def __init__(
        self,
        model: Model,
        model_name: str,
        max_batch_size: int = 4,
        cache_blocks: int = 1024,
        block_size: int = 16,
        prefill_budget_tokens: int = 512,
        default_namespace: str = "default",
    ) -> None:
        if not isinstance(default_namespace, str) or not default_namespace.strip():
            raise ValueError("default_namespace must be a non-empty string")
        config = model.config
        num_kv_heads = getattr(
            config, "num_key_value_heads", config.num_attention_heads
        )
        cache = PagedKVCache(
            KVCacheConfig(
                num_blocks=cache_blocks,
                block_size=block_size,
                num_layers=config.num_hidden_layers,
                num_kv_heads=num_kv_heads,
                head_dim=config.hidden_size // config.num_attention_heads,
                dtype=next(model.model.parameters()).dtype,
                device=model.device,
            )
        )
        self.model = model
        self.model_name = model_name
        self.default_namespace = default_namespace
        self.scheduler = PrefillDecodeScheduler(
            cache,
            max_batch_size=max_batch_size,
            prefill_budget_tokens=prefill_budget_tokens,
        )
        self.backend = HuggingFaceBackend(model, cache)
        self._incoming: asyncio.Queue[_RequestState] = asyncio.Queue()
        self._requests: Dict[str, _RequestState] = {}
        self._cancel_requested: set[str] = set()
        self._worker: Optional[asyncio.Task[None]] = None
        self._started = False

    async def start(self) -> None:
        """Start the single scheduler worker used by the service."""

        if not self._started:
            self._started = True
            self._worker = asyncio.create_task(
                self._run_worker(), name="nanoserve-scheduler"
            )

    async def stop(self) -> None:
        """Stop the worker and cancel requests still owned by the service."""

        self._started = False
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None

    async def submit(
        self,
        prompt_tokens: Tuple[int, ...],
        max_tokens: int,
        sampler: Sampler,
        namespace: Optional[str] = None,
    ) -> _RequestState:
        """Queue one request for continuous-batched inference."""

        if not self._started:
            raise APIError(
                "The inference service is not ready", 503, "service_unavailable"
            )
        if len(prompt_tokens) + max_tokens > self.scheduler.cache.capacity_tokens:
            raise APIError(
                "The requested prompt and generation limit exceed server KV capacity",
                400,
                "context_length_exceeded",
            )
        request_id = f"chatcmpl-{secrets.token_hex(12)}"
        resolved_namespace = self.default_namespace if namespace is None else namespace
        if not isinstance(resolved_namespace, str) or not resolved_namespace.strip():
            raise APIError("The cache namespace must be a non-empty string", 400)
        resolved_namespace = resolved_namespace.strip()
        state = _RequestState(
            request_id=request_id,
            model_name=self.model_name,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            namespace=resolved_namespace,
            sampler=sampler,
            events=asyncio.Queue(),
        )
        self._requests[request_id] = state
        await self._incoming.put(state)
        return state

    async def cancel(self, request_id: str) -> None:
        """Request cancellation without mutating scheduler state outside its worker."""

        state = self._requests.get(request_id)
        if state is not None and not state.terminal:
            state.cancelled = True
            self._cancel_requested.add(request_id)

    async def close_request(self, request_id: str) -> None:
        """Mark an HTTP consumer complete and release state after terminal cleanup."""

        state = self._requests.get(request_id)
        if state is not None:
            state.consumer_done = True
            if state.terminal:
                self._requests.pop(request_id, None)

    async def _run_worker(self) -> None:
        while self._started:
            if not self.scheduler.waiting_count and not self.scheduler.running_count:
                state = await self._incoming.get()
                self._admit(state)
            while not self._incoming.empty():
                self._admit(self._incoming.get_nowait())
            for request_id in tuple(self._cancel_requested):
                self._cancel_requested.discard(request_id)
                if request_id in self._requests:
                    try:
                        self.scheduler.cancel(request_id)
                    except (KeyError, ValueError):
                        pass
            if self.scheduler.waiting_count or self.scheduler.running_count:
                try:
                    await asyncio.to_thread(self.scheduler.step, self.backend)
                except (
                    Exception
                ) as exc:  # pragma: no cover - failure injection covers scheduler cleanup
                    await self._publish_worker_error(str(exc))
                await self._publish_updates()
            await asyncio.sleep(0)

    def _admit(self, state: _RequestState) -> None:
        try:
            self.scheduler.submit(
                state.prompt_tokens,
                state.max_tokens,
                request_id=state.request_id,
                sampler=state.sampler,
                namespace=state.namespace,
            )
        except Exception as exc:
            state.terminal = True
            state.events.put_nowait(
                _StreamEvent(done=True, finish_reason="error", error=str(exc))
            )

    async def _publish_worker_error(self, message: str) -> None:
        for state in self._requests.values():
            if not state.terminal:
                state.terminal = True
                await state.events.put(
                    _StreamEvent(done=True, finish_reason="error", error=message)
                )

    async def _publish_updates(self) -> None:
        for request_id, state in tuple(self._requests.items()):
            if state.terminal:
                continue
            try:
                snapshot = self.scheduler.get_request(request_id)
            except KeyError:
                continue
            generated = cast(Tuple[int, ...], snapshot["generated_tokens"])
            for token_id in generated[state.emitted_tokens :]:
                text = self.model.decode([token_id])
                state.emitted_tokens += 1
                state.completion_tokens += 1
                await state.events.put(_StreamEvent(text=text, token_id=token_id))
            phase = cast(str, snapshot["phase"])
            if phase in {
                RequestPhase.COMPLETED.value,
                RequestPhase.CANCELLED.value,
                RequestPhase.FAILED.value,
            }:
                state.terminal = True
                finish_reason = {
                    RequestPhase.COMPLETED.value: "stop",
                    RequestPhase.CANCELLED.value: "cancelled",
                    RequestPhase.FAILED.value: "error",
                }[phase]
                await state.events.put(
                    _StreamEvent(
                        done=True,
                        finish_reason=finish_reason,
                        usage=self._usage(state),
                        error=(
                            "inference failed"
                            if phase == RequestPhase.FAILED.value
                            else None
                        ),
                    )
                )
                if state.consumer_done:
                    self._requests.pop(request_id, None)

    async def collect(self, state: _RequestState) -> Tuple[str, _StreamEvent]:
        """Collect a non-streaming request from the same event channel as streaming."""

        text_parts: List[str] = []
        final = _StreamEvent(done=True, finish_reason="error")
        try:
            while True:
                event = await state.events.get()
                if event.error:
                    raise APIError(event.error, 500, "server_error")
                if event.done:
                    final = event
                    break
                text_parts.append(event.text)
        finally:
            await self.close_request(state.request_id)
        return "".join(text_parts), final

    def usage(self, state: _RequestState) -> Dict[str, int]:
        """Return OpenAI-style token usage for a request."""

        return self._usage(state)

    @staticmethod
    def _usage(state: _RequestState) -> Dict[str, int]:
        return {
            "prompt_tokens": len(state.prompt_tokens),
            "completion_tokens": state.completion_tokens,
            "total_tokens": len(state.prompt_tokens) + state.completion_tokens,
        }


def _error_payload(
    message: str, error_type: str, code: Optional[str] = None
) -> Dict[str, Any]:
    """Build the stable OpenAI error envelope."""

    return {
        "error": {"message": message, "type": error_type, "param": None, "code": code}
    }


def _messages_to_tokens(model: Model, messages: List[ChatMessage]) -> Tuple[int, ...]:
    """Apply the model chat template or use a deterministic plain-text fallback."""

    message_dicts = [message.model_dump() for message in messages]
    tokenizer = model.tokenizer
    try:
        if hasattr(tokenizer, "apply_chat_template"):
            rendered = tokenizer.apply_chat_template(
                message_dicts, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = "\n".join(
                f"{message.role}: {message.content}" for message in messages
            )
    except Exception as exc:
        raise APIError(f"Unable to format chat messages: {exc}") from exc
    token_ids = tokenizer.encode(rendered, add_special_tokens=True)
    if not token_ids:
        raise APIError("messages produced an empty prompt")
    return tuple(int(token_id) for token_id in token_ids)


def _sampler_for_request(request: ChatCompletionRequest) -> Sampler:
    """Create the configured per-request sampler."""

    if request.top_p != 1.0:
        return Sampler(
            strategy="top_p", temperature=request.temperature, top_p=request.top_p
        )
    if request.temperature != 0.0:
        return Sampler(strategy="temperature", temperature=request.temperature)
    return Sampler(strategy="greedy", temperature=0.0)


def _sse(data: Dict[str, Any] | str) -> str:
    """Serialize one SSE data frame."""

    payload = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"))
    return f"data: {payload}\n\n"


def create_app(
    model: Optional[Model] = None,
    model_name: Optional[str] = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    api_key: Optional[str] = None,
    max_batch_size: int = 4,
    cache_blocks: int = 1024,
    prefill_budget_tokens: int = 512,
    service: Optional[InferenceService] = None,
    namespace_resolver: Optional[NamespaceResolver] = None,
) -> FastAPI:
    """Create a configured FastAPI application.

    Tests should pass a prebuilt ``InferenceService``. The CLI passes a model
    name and loads weights exactly once during application construction.

    ``namespace_resolver`` is an optional trusted deployment hook. It receives
    the authenticated request and must return the tenant identity used for
    prefix-cache isolation. The OpenAI ``user`` request field is deliberately
    not used for this purpose because it is client-controlled.
    """

    if service is None:
        if model is None:
            if not model_name:
                raise ValueError("model or model_name is required")
            model = load_model(model_name, device=device, dtype=dtype)
        service = InferenceService(
            model,
            model_name or "nanoserve-model",
            max_batch_size=max_batch_size,
            cache_blocks=cache_blocks,
            prefill_budget_tokens=prefill_budget_tokens,
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await service.start()
        try:
            yield
        finally:
            await service.stop()

    app = FastAPI(title="NanoServe", version="0.1.0", lifespan=lifespan)
    app.state.service = service

    @app.exception_handler(APIError)
    async def handle_api_error(_: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.message, exc.code, exc.code),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        message = "; ".join(error["msg"] for error in exc.errors())
        return JSONResponse(
            status_code=422,
            content=_error_payload(
                message, "invalid_request_error", "validation_error"
            ),
        )

    async def authorize(request: Request) -> None:
        if api_key is None:
            return
        authorization = request.headers.get("authorization", "")
        scheme, _, supplied = authorization.partition(" ")
        if (
            scheme.lower() != "bearer"
            or not supplied
            or not secrets.compare_digest(supplied, api_key)
        ):
            raise APIError("Invalid API key", 401, "authentication_error")

    def resolve_namespace(request: Request) -> str:
        """Resolve a cache tenant from trusted application configuration."""

        if namespace_resolver is None:
            return service.default_namespace
        try:
            namespace = namespace_resolver(request)
        except Exception as exc:
            raise APIError(
                "Unable to resolve the authenticated cache namespace",
                503,
                "service_unavailable",
            ) from exc
        if not isinstance(namespace, str) or not namespace.strip():
            raise APIError(
                "The authenticated cache namespace is invalid", 500, "server_error"
            )
        return namespace.strip()

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {"status": "ok", "service": "nanoserve"}

    @app.get("/ready")
    async def ready() -> Dict[str, Any]:
        if not service._started:
            raise APIError(
                "The inference service is not ready", 503, "service_unavailable"
            )
        return {"status": "ready", "model": service.model_name}

    @app.get("/v1/models")
    async def models(request: Request) -> Dict[str, Any]:
        await authorize(request)
        return {
            "object": "list",
            "data": [
                {
                    "id": service.model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "nanoserve",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, payload: ChatCompletionRequest) -> Any:
        await authorize(request)
        if payload.model != service.model_name:
            raise APIError(
                f"The model `{payload.model}` does not exist", 404, "model_not_found"
            )
        prompt_tokens = _messages_to_tokens(service.model, payload.messages)
        state = await service.submit(
            prompt_tokens,
            payload.generation_limit,
            _sampler_for_request(payload),
            namespace=resolve_namespace(request),
        )
        created = int(time.time())

        if payload.stream:

            async def stream() -> AsyncIterator[str]:
                finished = False
                try:
                    yield _sse(
                        {
                            "id": state.request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": service.model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant"},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                    while True:
                        event = await state.events.get()
                        if event.error:
                            raise APIError(event.error, 500, "server_error")
                        if event.done:
                            finished = True
                            usage = (
                                event.usage
                                if payload.stream_options
                                and payload.stream_options.include_usage
                                else None
                            )
                            yield _sse(
                                {
                                    "id": state.request_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": service.model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {},
                                            "finish_reason": event.finish_reason,
                                        }
                                    ],
                                    **({"usage": usage} if usage else {}),
                                }
                            )
                            yield _sse("[DONE]")
                            return
                        yield _sse(
                            {
                                "id": state.request_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": service.model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": event.text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                finally:
                    if not finished:
                        await service.cancel(state.request_id)
                    await service.close_request(state.request_id)

            return StreamingResponse(
                stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Request-ID": state.request_id},
            )

        try:
            text, final = await service.collect(state)
        except asyncio.CancelledError:
            await service.cancel(state.request_id)
            raise
        if final.error:
            raise APIError(final.error, 500, "server_error")
        return {
            "id": state.request_id,
            "object": "chat.completion",
            "created": created,
            "model": service.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": final.finish_reason,
                }
            ],
            "usage": final.usage or service.usage(state),
        }

    return app


def main() -> None:
    """Start the NanoServe HTTP server."""

    parser = argparse.ArgumentParser(
        description="Start the NanoServe OpenAI-compatible API"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="float16"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--cache-blocks", type=int, default=1024)
    parser.add_argument("--prefill-budget-tokens", type=int, default=512)
    args = parser.parse_args()
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    app = create_app(
        model_name=args.model,
        device=args.device,
        dtype=dtype,
        api_key=args.api_key,
        max_batch_size=args.max_batch_size,
        cache_blocks=args.cache_blocks,
        prefill_budget_tokens=args.prefill_budget_tokens,
    )
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
