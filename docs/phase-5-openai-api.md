# Phase 5: OpenAI-Compatible API

## Goal

Expose NanoServe through the interface that existing OpenAI Python clients,
curl scripts, and simple HTTP applications already understand. The HTTP layer
reuses the integrated scheduler instead of creating an independent model loop
for every request.

## Supported surface

| Endpoint | Behaviour |
|---|---|
| `POST /v1/chat/completions` | JSON completion or SSE streaming response |
| `GET /v1/models` | Reports the configured model ID |
| `GET /health` | Process health check |
| `GET /ready` | Model and scheduler readiness check |

The request accepts chat messages, `max_tokens` or `max_completion_tokens`,
temperature, top-p, stream mode, and `stream_options.include_usage`. Greedy
decoding is the default. Unsupported options are rejected explicitly.

## Start the server

```bash
python -m nanoserve.api \
  --model hf-internal-testing/tiny-random-GPTNeoXForCausalLM \
  --device cuda \
  --port 8000 \
  --max-batch-size 4 \
  --cache-blocks 1024
```

Set `--api-key` to require `Authorization: Bearer <key>`. The configured Hugging
Face model ID is the only accepted request `model` value.

## Official OpenAI client

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="dummy")
response = client.chat.completions.create(
    model="hf-internal-testing/tiny-random-GPTNeoXForCausalLM",
    messages=[{"role": "user", "content": "Explain KV caching briefly."}],
    max_tokens=32,
)
print(response.choices[0].message.content)
```

Streaming uses the same client call:

```python
stream = client.chat.completions.create(
    model="hf-internal-testing/tiny-random-GPTNeoXForCausalLM",
    messages=[{"role": "user", "content": "Count from one to three."}],
    max_tokens=16,
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

## Curl smoke test

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer dummy' \
  -d '{
    "model": "hf-internal-testing/tiny-random-GPTNeoXForCausalLM",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 8,
    "stream": true
  }'
```

## Request lifecycle

1. FastAPI validates the request and checks the model ID and bearer key.
2. Messages use the tokenizer chat template when available.
3. The request enters one service queue and is submitted to
   `PrefillDecodeScheduler`.
4. The scheduler shares prefill/decode forwards with concurrent HTTP requests
   and enforces paged KV capacity.
5. The worker publishes token events to either the JSON collector or SSE stream.
6. Completion, cancellation, and model failure release scheduler and cache state.

## Error contract

Errors use the OpenAI-style shape:

```json
{
  "error": {
    "message": "Invalid API key",
    "type": "authentication_error",
    "param": null,
    "code": "authentication_error"
  }
}
```

Unsupported parameters are rejected rather than silently ignored.

## Validation

`tests/test_api.py` covers the official async OpenAI client for JSON and SSE,
usage chunks, authentication, unknown models, health, and readiness. The API
phase is accepted only after those tests, the full local suite, Black, flake8,
and a local HTTP smoke test pass.
