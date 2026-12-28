# NanoServe

**An LLM serving engine built from scratch, to do on one small GPU what the big engines do in a datacenter.**

Loading a language model is easy. Serving it to 32 people at once is the hard part: memory runs out, long prompts block short ones, and the GPU sits idle between requests. NanoServe takes on each of those problems with the ideas behind modern engines like vLLM, written in readable Python and PyTorch and measured at every step.

It speaks the OpenAI API, so an existing client works by changing one URL.

## The story in one table

Profile the engine, find where the time goes, rebuild that part, measure again. That loop doubled NanoServe's throughput. These are the results with 32 concurrent requests, TinyLlama 1.1B on a Tesla T4:

| Step | NanoServe | Share of vLLM's speed |
|---|---:|---:|
| Core engine | 95.89 tok/s | 22.4% |
| Keep the model's KV state between steps | 140.10 tok/s | 32.9% |
| Write the KV cache in batches | **198.79 tok/s** | **49.6%** |

**Twice the throughput, and already half the speed of vLLM, the industry benchmark, from an engine small enough to read.** The last step alone cut cache writes from 814 ms to 35 ms, a 23x drop.

## How it works

Think of a busy restaurant with one kitchen:

```
 requests ──► API ──► Scheduler ──► Model ──► Sampler ──► streamed tokens
                         │            ▲
                         ▼            │
                      Paged KV cache ─┘
```

| Idea | In plain words | What it brings |
|---|---|---|
| **Continuous batching** | A new guest sits down as soon as a chair is free, not when the whole table leaves | The batch is refilled at every step |
| **Paged KV cache** | Memory is handed out in small blocks as a conversation grows, not reserved up front | 42 to 46% less reserved cache memory at 4 to 32 sequences |
| **Prefix caching** | A shared opening, such as a system prompt, is computed once and reused | Lookup stays at 0.7 µs, even with 1,024 cached prefixes |
| **Speculative decoding** | A small model guesses ahead and the large one checks the guesses | Greedy output matches the target model token for token |
| **SLO-aware prefill** | Short prompts do not wait behind long ones | Median time to first token falls from 7.8 s to 1.8 s at 32 mixed requests |
| **Fused Triton attention** | One GPU kernel reads the paged cache directly | 2.2x to 2.4x faster than the PyTorch SDPA path, per attention call |
| **int8 weights** | The model is stored in fewer bits | 44% smaller, with perplexity within 0.4% on a small calibration set |

## Built to be trusted

- **Correct first.** Greedy output is compared with Hugging Face token by token on more than 50 prompts.
- **Clean under pressure.** Requests are cancelled mid-generation in stress tests, and every cache block comes back.
- **Tested.** 258 tests passed at 90.59% coverage in the latest recorded run.
- **Private by design.** Cached prefixes are kept apart by trusted identity, so one caller cannot reuse another's.
- **Evidence-led.** Every optimization has a [written report](docs/learning/optimization-reports/) with its measurements and the decision they led to.

## Quick start

Needs Python 3.10 or 3.11. A CUDA GPU is recommended; 4 GB is enough for TinyLlama.

```bash
git clone https://github.com/Siddhesh-source/nanoserve.git
cd nanoserve
pip install -e .
python -m nanoserve.api --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --device cuda
```

Then talk to it with the client you already use:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
stream = client.chat.completions.create(
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    messages=[{"role": "user", "content": "Explain a KV cache in one line."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

| Server option | Default | Purpose |
|---|---|---|
| `--max-batch-size` | 4 | Requests that run together |
| `--cache-blocks` | 1024 | Size of the paged KV cache |
| `--prefill-budget-tokens` | 512 | Prompt tokens processed per step |
| `--dtype` | `float16` | `float32`, `float16` or `bfloat16` |
| `--api-key` | none | Require a key on requests |

The server runs the core engine. Switch on speculative decoding, int8, Triton attention and the fastest KV paths through the Python API and the benchmark scripts.

## Find your way around

| Path | What is inside |
|---|---|
| `nanoserve/engine/` | Scheduler and model backend, the heart of the engine |
| `nanoserve/cache.py` | Paged KV cache, prefix reuse and eviction |
| `nanoserve/speculative.py` | Draft-and-verify decoding |
| `nanoserve/triton_attention.py` | Fused GPU attention kernel |
| `nanoserve/quantization.py` | int8 backends |
| `nanoserve/api.py` | OpenAI-compatible server with streaming |
| `benchmarks/` | A script for every measurement above |

## Results and method

Every number here comes from a recorded run with its hardware, workload and method: [vLLM comparison](docs/benchmarks/vllm-comparison.md), [paged cache](docs/benchmarks/paged-kv-cache.md), [prefix cache](docs/benchmarks/prefix-cache-optimization.md), [prefill scheduling](docs/benchmarks/slo-adaptive-prefill.md), [Triton attention](docs/benchmarks/fused-paged-attention.md), [quantization](docs/benchmarks/weight-quantization.md). The T4 is used for the vLLM comparison and an RTX 3050 laptop GPU for scheduling, attention and int8.

For the design, read the [architecture guide](docs/ARCHITECTURE.md). To run the tests:

```bash
pip install -e ".[dev]"
pytest
```

## License

[MIT](LICENSE)
