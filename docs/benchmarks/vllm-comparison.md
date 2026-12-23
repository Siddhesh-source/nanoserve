# NanoServe versus vLLM comparison

## Purpose

This benchmark compares NanoServe and vLLM on the same TinyLlama model, prompt
set, dtype, output limit, concurrency matrix, and repetition count. Each
backend runs in a separate child process so CUDA allocators and model state do
not contaminate the other backend.

The benchmark is optional. vLLM is not a NanoServe runtime dependency and is
not installed on the Windows RTX 3050 development machine. The vLLM half must
run in a Linux CUDA environment such as the project's Kaggle T4 environment.

## Reproduction

NanoServe local smoke run:

```powershell
$env:PYTHONPATH = (Get-Location).Path
py -3.10 -m benchmarks.compare_vllm `
  --backends nanoserve --concurrencies 1,4,16 `
  --warmups 1 --repetitions 3 --max-new-tokens 8 `
  --output results/vllm_comparison
```

Linux CUDA comparison environment:

```bash
pip install vllm
export PYTHONPATH="$PWD"
python -m benchmarks.compare_vllm \
  --backends nanoserve,vllm \
  --concurrencies 1,4,16,32 \
  --warmups 1 --repetitions 3 --max-new-tokens 8 \
  --output results/vllm_comparison
```

The exact vLLM release, CUDA version, GPU, driver, and model revision must be
recorded with the generated JSON before interpreting a gap. The script writes
CSV, JSON, and a throughput PNG with the same stem.

## Failure diagnostics

Each isolated backend child prints a `NANOSERVE_BENCHMARK_RUNTIME` JSON line to
stderr before loading the model. It contains only non-secret environment facts:
Python executable/version, platform, Torch/Transformers/vLLM versions, CUDA
availability, GPU name, and workload parameters. If a child exits unsuccessfully,
the parent preserves that runtime line, the full child traceback, stdout, stderr,
exit status, and command. This makes dependency, CUDA, model-loading, and
benchmark-code failures distinguishable from a queue or allocation failure.

The parent bounds captured diagnostics at 12,000 characters and keeps the tail
when a dependency emits excessive output. This prevents a failed run from
flooding notebook logs while retaining the exception that identifies the root
cause.

The Kaggle runner must install the supported Transformers compatibility window
before importing NanoServe. Kaggle's base image currently provides a newer
Transformers release whose Llama implementation expects a modern `Cache` object
with `get_query_offset`; NanoServe's tested adapter intentionally uses the
legacy tuple cache format from Transformers 4.41.2. The runner therefore pins
`transformers==4.41.2` and does not install vLLM for the NanoServe-only smoke
stage.

## Metrics and limitations

NanoServe reports scheduler event p95 TTFT, p95 inter-token latency, generated
tokens per second, peak allocated CUDA memory, and paged-cache cleanup. The
current vLLM adapter uses the official offline `LLM.generate` API, which exposes
completed outputs but not token arrival timestamps. Therefore vLLM TTFT and
inter-token fields are deliberately `null`, not estimated.

Throughput is comparable only when prompt text, generation limit, dtype, model
revision, concurrency, warmup, and repetitions match. Peak memory is reported
as allocated CUDA memory and can differ from a backend's reserved or custom
allocator footprint. It is a diagnostic comparison, not a universal ranking.

## Local RTX 3050 smoke evidence

The NanoServe-only smoke run completed with cleanup checks passing:

| Concurrency | Prompt tokens | Generated tokens | Throughput | p95 TTFT | Peak memory | Cleanup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 4 | 1.68 tok/s | 2,268 ms | 2,112.7 MB | pass |
| 4 | 58 | 16 | 31.57 tok/s | 269 ms | 2,118.5 MB | pass |

These are a local NanoServe smoke run with zero warmups and one repetition,
not a NanoServe-versus-vLLM result. The vLLM comparison remains pending until a
Linux CUDA environment executes the same command.

## Next step

Run the scripted matrix on a Kaggle T4, then use the resulting gap to select one
optimization target. Do not claim vLLM parity from the local smoke evidence.
