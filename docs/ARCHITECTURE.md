# NanoServe Architecture

**Version:** 0.1.0  

## Overview

NanoServe is a lightweight LLM serving engine implementing modern inference optimizations. This document describes the system architecture, component interactions, and design decisions.

## Inference engine ownership

The public `nanoserve.engine` import is now a compatibility package. Its
implementation is split by change boundary:

| Module | Owns | Must not own |
| --- | --- | --- |
| `nanoserve/engine/types.py` | Request phases, immutable batch items, backend protocol, and shared request state | Model execution or cache allocation |
| `nanoserve/engine/backend.py` | Hugging Face prefill/decode, cache materialization, GPT-NeoX compatibility, and sampling calls | Admission, lifecycle, or HTTP concerns |
| `nanoserve/engine/scheduler.py` | Admission, prefill/decode phase transitions, completion, cancellation, cleanup, and metrics | Transformer-family internals |
| `nanoserve/engine/__init__.py` | Stable re-exports for existing callers | Business logic |

```text
API -> PrefillDecodeScheduler -> InferenceBackend
             |                         |
             v                         v
          PagedKVCache        HuggingFaceBackend
                                      |
                                      v
                             GPT-NeoX / HF model
```

The migration is intentionally a compatibility-preserving slice. Existing
imports such as `from nanoserve.engine import HuggingFaceBackend` continue to
work, while focused tests can target scheduler lifecycle, backend compatibility,
and shared contracts independently.

## System Architecture

```
┌───────────────────────────────────────────────────────────┐
│                     Client Applications                    │
│              (OpenAI SDK, curl, custom clients)           │
└─────────────────────────┬─────────────────────────────────┘
                          │ HTTP/SSE
                          ▼
┌───────────────────────────────────────────────────────────┐
│                   FastAPI Server (api.py)                 │
│  • /v1/chat/completions endpoint                          │
│  • Request validation & streaming response                │
│  • OpenAI-compatible interface                            │
└─────────────────────────┬─────────────────────────────────┘
                          │
                          ▼
┌───────────────────────────────────────────────────────────┐
│              Scheduler (scheduler.py)                      │
│  • Continuous batching logic                              │
│  • Admission control (check available KV blocks)          │
│  • Batch formation (prefill + decode)                     │
│  • Chunked prefill for long prompts                       │
└───────┬───────────────────────┬───────────────────────────┘
        │                       │
        ▼                       ▼
┌──────────────────┐    ┌──────────────────────┐
│  KV Cache        │    │  Model Engine        │
│  (cache.py)      │◄───┤  (model.py)          │
│                  │    │                      │
│ • Paged blocks   │    │ • Forward pass       │
│ • Block tables   │    │ • Attention + FFN    │
│ • Prefix match   │    │ • PyTorch/Triton     │
└──────────────────┘    └──────────┬───────────┘
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │  Sampler             │
                        │  (sampling.py)       │
                        │                      │
                        │ • Greedy             │
                        │ • Top-p / Top-k      │
                        │ • Speculative verify │
                        └──────────────────────┘
```

## Component Details

### 1. API Server (`api.py`)

**Responsibility:** HTTP interface for clients

**Key Features:**
- OpenAI-compatible `/v1/chat/completions` endpoint
- Request validation with Pydantic models
- Server-Sent Events (SSE) for streaming
- Error handling and rate limiting

**Data Flow:**
1. Receive chat completion request
2. Validate request format and parameters
3. Submit to scheduler
4. Stream generated tokens back to client
5. Handle interruptions and errors

**Interface:**
```python
POST /v1/chat/completions
Content-Type: application/json

{
  "model": "TinyLlama-1.1B",
  "messages": [...],
  "temperature": 0.7,
  "stream": true
}
```

### 2. Scheduler (`nanoserve/engine/scheduler.py`)

**Responsibility:** Manage multiple concurrent requests efficiently

**Current implementation:** `ContinuousBatchScheduler` keeps waiting, running,
and completed queues. Each `step()` admits available requests, passes immutable
sequence snapshots to one batched model callback, retires EOS or length-limited
sequences, and refills newly available slots. Model attention and HTTP serving
are separate phases.

`PrefillDecodeScheduler` extends this lifecycle with explicit prompt prefill and
decode phases. It reserves prompt plus generation capacity in `PagedKVCache`,
limits prompt work with a prefill budget, releases cache blocks on completion,
cancellation, or backend failure, and records TTFT, queue, utilization, and KV
capacity metrics. `HuggingFaceBackend` reconstructs model `past_key_values`
from the authoritative paged cache and batches compatible prefill chunks plus
decode requests. The current direct attention implementation is a readable
reference path; fused kernel work remains a separate optimization phase.

Phase 6 adds a GPT-NeoX-specific direct path: decode reads K/V from paged
blocks through `paged_decode_attention` instead of compacting them first.
Unsupported architectures retain the compact Hugging Face fallback until they
have their own correctness adapter.

**Core Algorithm:**
```python
def step():
    # 1. Admission: Add waiting requests if blocks available
    for request in waiting_queue:
        if cache.can_allocate(request):
            allocate_blocks(request)
            running_batch.add(request)
    
    # 2. Batch formation with chunked prefill
    prefill_tokens = []
    decode_tokens = []
    for seq in running_batch:
        if seq.is_prefilling:
            # Chunk large prompts
            chunk = seq.next_chunk(max_tokens=512)
            prefill_tokens.append(chunk)
        else:
            decode_tokens.append(seq.last_token)
    
    # 3. Forward pass
    logits = model.forward(prefill_tokens + decode_tokens)
    
    # 4. Sample and update
    for seq, next_token in zip(running_batch, logits):
        seq.append(next_token)
        if seq.finished:
            cache.free(seq)
            running_batch.remove(seq)
```

**Key Decisions:**
- **Continuous vs Static Batching:** Dynamic admission every step vs fixed batch
- **Chunked Prefill:** Split long prompts to avoid blocking decode requests
- **Preemption:** Low-priority sequences can be paused if memory tight

### 3. KV Cache (`cache.py`)

**Responsibility:** Efficient memory management for attention states

**Design:**
```
Traditional Cache (Naive):
Seq1: [K1, K2, K3, ...]  Contiguous, pre-allocated max_len
Seq2: [K1, K2, ...]
→ Wastes memory, internal fragmentation

Paged Cache (NanoServe):
Block Pool: [Block0] [Block1] [Block2] ... [BlockN]
            (16 tokens each)

Seq1 Block Table: [0, 2, 5]  → Uses blocks 0, 2, 5
Seq2 Block Table: [1, 3]     → Uses blocks 1, 3
→ Flexible, low fragmentation, shareable
```

**Current implementation:** `nanoserve/cache.py` provides the block allocator,
logical read/write API, block-shaped `gather_blocks` view consumed by the
GPT-NeoX direct decode path, and a complete-block prefix index. Prefix entries
are reference-counted and shared sequences use copy-on-write before mutation.
Automatic prefix eviction and model-family adapters remain separate phases.

**Prefix caching:**

`PrefillDecodeScheduler._admit_requests` asks the cache for the longest exact
token prefix made of complete blocks. The cache shares those block IDs and
reserves private blocks for the remainder. After successful prefill,
`register_prefix` indexes complete prompt blocks. A write to a shared block
copies it first, so one request cannot corrupt another request or the prefix
index.

Prefix entries are namespaced. `PagedKVCache` defaults to the `default`
namespace for compatibility, while `PrefillDecodeScheduler.submit` carries a
request namespace through lookup, allocation, and registration. The API uses
the configured `namespace_resolver` hook when present; otherwise it uses the
service default. The OpenAI `user` field is intentionally ignored for cache
identity because it is client-controlled. This is a cache-isolation boundary,
not an authentication mechanism: production deployments must derive the
resolver result from a trusted authenticated tenant identity. Prefixes are
never reused across namespaces, even when token tuples are identical.

**Memory Layout:**
```
Block: [16 tokens x hidden_dim x num_layers x (K, V)]
      ≈ 16 × 2048 × 24 × 2 × 2 bytes (fp16)
      ≈ 3 MB per block

T4 GPU (16 GB):
- Model weights: ~2 GB (1B params)
- Activations: ~1 GB
- Available for KV: ~13 GB
- Max blocks: ~4300
- Max tokens cached: ~68K
```

### 4. Model Engine (`model.py` and `nanoserve/engine/backend.py`)

**Responsibility:** Execute transformer forward pass

**Components:**
1. **Weight Loading:** Load from Hugging Face checkpoint
2. **Attention:** Paged attention with block tables
3. **Feed-Forward:** Standard transformer FFN
4. **Kernels:** PyTorch baseline + optional Triton

**Current implementation:** `ModelLoader` loads configuration, tokenizer, and
weights through the Hugging Face `Auto*` APIs with remote code disabled. The
`Model` wrapper exposes `forward`, `encode`, `decode`, and correctness-first
`generate` methods. Generation defaults to greedy argmax and accepts the
unified sampler for temperature, top-k, or top-p decoding. Each decoding step
currently recomputes the full sequence; KV-cache decoding is the next phase.

**Paged Attention:**
```python
def paged_attention(
    q: Tensor,  # (batch, heads, 1, head_dim) for decode
    block_tables: Tensor,  # (batch, max_blocks)
    block_data: Tensor,  # (num_blocks, block_size, heads, head_dim)
) -> Tensor:
    """Compute attention over paged KV blocks."""
    batch_size = q.shape[0]
    outputs = []
    
    for b in range(batch_size):
        # Gather K, V from blocks
        blocks = block_tables[b]
        k = block_data[blocks]  # (num_blocks, block_size, heads, head_dim)
        v = block_data[blocks]
        
        # Standard attention
        scores = torch.matmul(q[b], k.transpose(-2, -1))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        outputs.append(out)
    
    return torch.stack(outputs)
```

### 5. Sampler (`sampling.py`)

**Responsibility:** Generate next token from logits

**Strategies:**
```python
def sample(logits: Tensor, method: str, **kwargs) -> int:
    if method == "greedy":
        return logits.argmax(dim=-1)
    
    elif method == "top_p":
        # Nucleus sampling
        probs = torch.softmax(logits, dim=-1)
        sorted_probs, indices = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        
        # Remove tokens with cumulative prob > p
        mask = cum_probs > kwargs["top_p"]
        sorted_probs[mask] = 0
        
        # Renormalize and sample
        probs = sorted_probs / sorted_probs.sum()
        return torch.multinomial(probs, 1)
    
    elif method == "speculative":
        # Draft model proposes, main model verifies
        draft_tokens = draft_model.sample_n(n=5)
        verify_probs = main_model.verify(draft_tokens)
        
        # Accept/reject each token
        accepted = []
        for token, prob in zip(draft_tokens, verify_probs):
            if random() < prob:
                accepted.append(token)
            else:
                break
        return accepted
```

## Data Flow Example

**Single Request Lifecycle:**

1. **Request arrives:**
   ```json
   POST /v1/chat/completions
   {"messages": [{"role": "user", "content": "Hello"}]}
   ```

2. **Scheduler admits:**
   - Check available KV blocks: `cache.free_blocks >= 10` ✓
   - Allocate blocks: `seq.block_table = [0, 1, 2, ...]`
   - Add to running batch

3. **Prefill phase:**
   ```python
   # Tokenize prompt
   input_ids = [128000, 9906]  # "Hello"
   
   # Forward pass (all prompt tokens at once)
   logits = model.forward(input_ids, block_tables)
   
   # Sample first output token
   next_token = sampler.sample(logits[-1])  # 128001 "Hi"
   ```

4. **Decode phase:**
   ```python
   # For each subsequent token
   for step in range(max_tokens):
       # Forward pass (one token)
       logits = model.forward([next_token], block_tables)
       next_token = sampler.sample(logits)
       
       # Stream to client
       yield f"data: {next_token}\n\n"
       
       if next_token == EOS:
           break
   ```

5. **Cleanup:**
   ```python
   # Free allocated blocks
   cache.free(seq.block_table)
   
   # Remove from running batch
   scheduler.running.remove(seq)
   ```

## Advanced Features

### Prefix Caching

**Problem:** Repeated system prompts waste compute

**Solution:** Cache and reuse KV blocks for common prefixes

```
Request 1: "You are a helpful assistant. What is 2+2?"
           └─────── prefix ──────┘  └─ unique ─┘

Request 2: "You are a helpful assistant. What is 3+3?"
           └─────── REUSE ───────┘  └─ unique ─┘
```

**Implementation:**
- Hash first N tokens of prompt
- Store block tables in prefix cache
- On cache hit, copy block references (no recomputation)

**Impact:** 50-70% reduction in TTFT for repeated prefixes

### Speculative Decoding

**Problem:** Generation is sequential and memory-bound

**Solution:** Use fast draft model to propose multiple tokens in parallel

```
Step 1: Draft model (TinyLlama-1B) proposes 5 tokens
        [42, 23, 91, 15, 67]

Step 2: Main model (Pythia-1.3B) verifies all 5 in one pass
        Accept: [42, 23, 91] ✓✓✓
        Reject: [15, 67] ✗✗

Step 3: Output accepted tokens, resample from main model
```

**Requirements:**
- Draft model must be much faster (smaller)
- Sampling distributions should align reasonably
- Verification is exact (no quality loss)

**Impact:** 1.3-1.8× speed-up with zero quality degradation

### Chunked Prefill

**Problem:** Long prompts block decode of other sequences

**Solution:** Split prefill into chunks, interleave with decode

```
Without chunking:
Seq1 (prefill, 2048 tok): ████████████████████ (200ms)
Seq2 (decode, 1 tok):                             █ (5ms)
                           ↑ Seq2 waits 200ms

With chunking:
Seq1 chunk 1 (512 tok): ████ (50ms)
Seq2 decode:                █ (5ms)
Seq1 chunk 2 (512 tok):      ████ (50ms)
Seq2 decode:                     █ (5ms)
                           ↑ Seq2 waits max 50ms
```

**Impact:** Reduces p95 latency for decode under mixed workload

## Performance Considerations

### Bottlenecks

1. **Memory Bandwidth:** Decode is memory-bound (small arithmetic intensity)
2. **Kernel Launch:** PyTorch overhead for small batches
3. **Synchronization:** CPU-GPU transfers for sampling

### Optimizations

1. **Triton Kernels:** Fuse operations (RMSNorm + residual)
2. **In-place Operations:** Reduce memory allocations
3. **Async Sampling:** Overlap GPU compute with CPU sampling

### Expected Performance

| Metric | Naive | NanoServe | vLLM |
|--------|-------|-----------|------|
| Throughput (tok/s) | 100 | 300 | 600 |
| TTFT (ms) | 500 | 250 | 150 |
| Memory per seq (MB) | 50 | 20 | 15 |

## Testing Strategy

1. **Unit Tests:** Each component in isolation
2. **Integration Tests:** End-to-end API calls
3. **Correctness Tests:** Compare with Hugging Face
4. **Performance Tests:** Measure against baselines
5. **Stress Tests:** Many concurrent requests

## Future Work

- **Multi-GPU:** Tensor parallelism for larger models
- **Quantization:** 4-bit weights (GPTQ, AWQ)
- **Flash Attention:** IO-efficient attention
- **Mixed Batch:** Different models in same batch

---

**Document Status:** Living document, updated as implementation progresses  
**Last Updated:** December 19, 2026

### Weight-only quantization (opt-in)

`nanoserve/quantization.py` replaces eligible floating-point linear layers
with per-output-channel int8 weights and float32 scales. The portable
reference path prioritizes memory accounting and correctness. The opt-in CUDA
int8 GEMM backend uses per-token activation scales and integer accumulation,
but remains experimental because the RTX 3050 benchmark is slower than fp16.
An optional bitsandbytes functional backend is available through the
`quantization` extra and remains opt-in until its serving benchmark improves.
The batch-scaling experiment shows a 30.9% aggregate prefill-proxy gain at
batch 16, but no promotion is made for low-concurrency serving.
