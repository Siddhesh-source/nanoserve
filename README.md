# NanoServe

> LLM serving engine implementing modern inference optimizations

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://github.com/Siddhesh-source/nanoserve/actions/workflows/ci.yml/badge.svg)](https://github.com/Siddhesh-source/nanoserve/actions)

NanoServe is an LLM inference engine implementing PagedAttention, continuous batching, prefix caching, and speculative decoding in Python and PyTorch. It serves small language models (0.5-1.5B parameters) through an OpenAI-compatible API.

## Features

### Completed

- [x] Hugging Face model loading for small causal language models
- [x] Greedy decoding with token-for-token Hugging Face correctness checks
- [x] Temperature, top-k, and top-p sampling
- [x] 50+ diverse correctness prompts and multi-token generation tests
- [x] Paged KV cache allocation and memory comparison benchmark
- [x] Continuous batching scheduler and throughput comparison benchmark
- [x] OpenAI-compatible `/v1/chat/completions` with JSON and SSE streaming
- [x] Integrated API lifecycle, auth, health, model discovery, and cancellation tests
- [x] GPT-NeoX direct paged-attention decode reference path
- [x] Complete-block prefix KV caching with copy-on-write isolation

### Planned

- Automated benchmark harness
- Speculative decoding with draft model
- Chunked prefill for long prompts
- int8 weight quantization
- Custom Triton kernels
- Comparison benchmarks against vLLM

## Installation

```bash
git clone https://github.com/Siddhesh-source/nanoserve.git
cd nanoserve
pip install -r requirements.txt
```

For development:
```bash
pip install -e ".[dev]"
pre-commit install
```

## Usage

### Start Server

```bash
# Download model
python scripts/download_model.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Start server (the model ID is also the API `model` value)
python -m nanoserve.api \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --device cuda \
    --port 8000
```

### Client Examples

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

response = client.chat.completions.create(
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    messages=[
        {"role": "user", "content": "What is 2+2?"}
    ],
    stream=True
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

Additional examples in `examples/`.

## Architecture

```
API Server (FastAPI)
    ↓
Scheduler
  - Continuous batching
  - Chunked prefill
    ↓
├─ KV Cache (paged blocks, prefix reuse)
├─ Model (PyTorch, optional Triton kernels)
└─ Sampler (greedy, top-p, speculative)
```

The scheduler dynamically admits and removes sequences every step. The paged KV cache uses fixed-size blocks instead of contiguous tensors, reducing memory fragmentation. Prefix caching reuses blocks for repeated prompt prefixes.

Detailed architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Benchmarking

```bash
make benchmark

# Phase 2: paged versus naive KV memory
make memory-benchmark

# Phase 3: continuous versus static batching
make throughput-benchmark
```

Generates:
- `results/correctness.txt` - Token-by-token comparison with Hugging Face
- `results/throughput.png` - Tokens/second at varying concurrency
- `results/latency.png` - TTFT and per-token latency
- `results/memory.png` - GPU memory usage
- `results/paged_kv_memory.png` - Paged versus naive KV storage
- `results/continuous_batching_throughput.png` - Continuous versus static batching
- `results/vllm_comparison.png` - Head-to-head with vLLM

Methodology: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)

## Testing

```bash
# Run all tests
pytest

# With coverage
pytest --cov=nanoserve --cov-report=html

# Specific test suites
pytest tests/test_correctness.py
pytest tests/test_performance.py -v
```

Target: >90% coverage on core modules (`model`, `cache`, `scheduler`, `sampling`).

## Configuration

Server options:
```bash
python -m nanoserve.api \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --port 8000 \
    --max-batch-size 32 \
    --block-size 16 \
    --gpu-memory-utilization 0.9
```

See `python -m nanoserve.api --help` for all options.

The API supports `max_tokens` or `max_completion_tokens`, greedy decoding by
default, temperature/top-p sampling, `stream_options.include_usage`, bearer
authentication with `--api-key`, `GET /health`, `GET /ready`, and
`GET /v1/models`. Unsupported features return an OpenAI-style error envelope
instead of being silently ignored.

## Project Structure

```
nanoserve/
├── nanoserve/           # Core package
│   ├── model.py         # Model loading and forward pass
│   ├── cache.py         # Paged KV cache
│   ├── scheduler.py     # Continuous batching scheduler
│   ├── sampling.py      # Sampling strategies
│   ├── api.py           # FastAPI server
│   └── benchmark.py     # Benchmark utilities
├── tests/               # Test suite
├── benchmarks/          # Benchmark scripts
├── examples/            # Usage examples
├── docs/                # Documentation
└── scripts/             # Utility scripts
```

## Requirements

- Python 3.10 or 3.11
- PyTorch 2.7.1 (see the dependency policy for CPU/CUDA wheels)
- CUDA 11.8+ (for GPU inference)
- 16GB+ VRAM recommended

## Documentation

- [Dependency policy and tested versions](docs/DEPENDENCIES.md)
- [Architecture](docs/ARCHITECTURE.md) - System design and components
- [Benchmarks](docs/BENCHMARKS.md) - Performance methodology
- [OpenAI API phase](docs/phase-5-openai-api.md) - API contract and examples
- [Modular engine phase](docs/phase-7-modular-engine.md) - Ownership map and migration rationale
- [API Reference](docs/API.md) - REST API specification
- [Contributing](CONTRIBUTING.md) - Contribution guidelines

## Technical Highlights

**Paged KV Cache**: Fixed-size blocks (16 tokens) with block tables per sequence. Reduces memory fragmentation compared to contiguous allocation.

**Continuous Batching**: Dynamic admission control. Sequences enter and exit the batch every step rather than fixed batching windows.

**Prefix Caching**: Hash-based prefix matching. Reuses cached blocks for repeated system prompts, reducing time to first token.

**Speculative Decoding**: Small draft model proposes multiple tokens in parallel. Main model verifies in a single forward pass, maintaining output quality.

## Implementation References

Based on techniques from:
- vLLM: PagedAttention and continuous batching
- SGLang: Structured generation patterns
- TGI: Production serving architecture

## Papers

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)

## License

MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

- vLLM Team for PagedAttention and continuous batching innovations
- Hugging Face for model hub and transformers library
- Triton for accessible GPU kernel programming
- FastAPI for async server framework
