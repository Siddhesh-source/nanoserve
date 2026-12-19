# Phase 2: Paged KV Cache Scope

## Goal

Provide fixed-size KV storage blocks and a per-sequence block table so growing
sequences do not require repeated concatenation and copying.

## In scope

- `nanoserve/cache.py`: configuration, block allocation, release, block tables,
  and logical KV read/write operations.
- Unit tests for allocation, growth, release, capacity failure, cross-block
  storage, and 1/4/16/32 concurrent sequences.
- `benchmarks/memory.py`: deterministic naive-versus-paged memory comparison,
  CSV output, and PNG chart.
- Architecture and benchmark documentation.

## Out of scope

- Changing Hugging Face model loading or sampling.
- Wiring `past_key_values` into attention.
- Cache eviction, prefix sharing, continuous batching, or GPU kernel work.
- CI GPU runs or claims about end-to-end latency.

## Acceptance criteria

1. Cache growth allocates only newly required blocks and preserves existing
   logical token positions.
2. A failed allocation leaves the sequence and free-block pool unchanged.
3. The memory benchmark produces rows for 1, 4, 16, and 32 sequences and a
   comparison chart showing paged storage below naive padded storage.
4. Local Black, flake8, and pytest checks pass.

## Rollback

The phase is isolated to the cache module, tests, benchmark, and documentation.
Removing the phase commit restores the model-loading-only state without changing
the existing decoder behavior.
