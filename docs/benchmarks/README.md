# Benchmark Writeups

These pages are the illustrative benchmark record for NanoServe. Read them in
this order:

1. [Correctness](correctness.md): establish that output quality is preserved.
2. [Paged KV cache](paged-kv-cache.md): establish the memory mechanism.
3. [Continuous batching policy](continuous-batching-policy.md): isolate the scheduler idea.
4. [Real GPU throughput](real-gpu-throughput.md): measure the actual model path.
5. [Integrated inference](integrated-inference.md): verify the pieces work together.

Each page separates measured facts, interpretation, and limitations. This is
intentional: a benchmark is useful only when a reviewer can reproduce it and
understand the boundary of the claim.
