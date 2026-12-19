# Examples

This directory contains example scripts demonstrating NanoServe usage.

## Basic Usage

### 1. Simple Chat (`chat_client.py`)
```bash
python examples/chat_client.py
```
Basic chat completion with OpenAI-compatible client.

### 2. Streaming Response (`streaming.py`)
```bash
python examples/streaming.py
```
Server-sent events streaming for real-time responses.

### 3. Batch Inference (`batch_inference.py`)
```bash
python examples/batch_inference.py --input prompts.txt
```
Process multiple prompts efficiently with continuous batching.

### 4. Custom Sampling (`custom_sampling.py`)
```bash
python examples/custom_sampling.py --temperature 0.8 --top_p 0.95
```
Demonstrates various sampling strategies.

### 5. Paged KV memory benchmark
```bash
python benchmarks/memory.py --output-dir results
```
Generates the CSV data and comparison chart for 1, 4, 16, and 32 concurrent
sequences. This benchmark measures reserved storage analytically and does not
require loading model weights.

### 6. Continuous batching throughput benchmark
```bash
python -m benchmarks.throughput --output-dir results
```
Compares a scheduler that refills completed request slots with static batches
that wait for their slowest request.

## Advanced Examples

### 7. Prefix Caching (`prefix_cache_demo.py`)
Shows TTFT improvement with repeated system prompts.

### 8. Speculative Decoding (`speculative_demo.py`)
Demonstrates draft model acceleration.

### 9. Load Testing (`load_test.py`)
Stress test with many concurrent requests.

## Running the Server

Start the server before running examples:
```bash
# Option 1: Using make
make serve

# Option 2: Direct Python
python -m nanoserve.api --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --port 8000

# Option 3: With options
python -m nanoserve.api \
    --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --port 8000 \
    --max-batch-size 32 \
    --block-size 16
```

## Example Output

```python
# chat_client.py output
User: What is 2+2?
Assistant: 2 + 2 equals 4.

Time to first token: 45ms
Total time: 230ms
Tokens/second: 28.5
```
