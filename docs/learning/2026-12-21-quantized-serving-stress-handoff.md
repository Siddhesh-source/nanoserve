# Learning handoff: quantized serving stress

## Phase concepts

| Priority | Concept | Why it matters | Project location | Order |
|---|---|---|---|---|
| P1 | Request lifecycle invariants | Cancellation must not leak work or KV memory | `nanoserve/engine/scheduler.py`, stress benchmark | 1 |
| P1 | Workload validity | A benchmark can be numerically precise and still test the wrong traffic pattern | `benchmarks/quantization_serving_stress.py` | 2 |
| P1 | Evidence versus claim | A controlled replay supports only the workload and hardware measured | `docs/benchmarks/quantization-serving-stress.md` | 3 |
| P2 | Backend isolation | Comparisons require fresh, correctly transformed model state | benchmark variant loop | 4 |
| P2 | Bounded failure diagnostics | A test harness must fail with state, not hang silently | drain guard in benchmark | 5 |
| P2 | Throughput/latency/memory trade-off | Optimizing one dimension can worsen another | quantized backend results | 6 |

## Ownership prompts

- Why does the benchmark clear prefix cache after requests are terminal?
- Why is 30% batch utilization at concurrency 16 expected for this replay?
- Why can a memory win fail to become a serving-throughput win?
- What additional trace would distinguish scheduler overhead from GEMM cost?

## Status

The implementation and gate are complete for the controlled local workload.
Concept understanding remains **currently learning** until the phase assessment
answers the prompts above and explains the backend promotion decision.
