# Learning Handoff: Fused CUDA int8 GEMM

The project now has two explicit quantized execution choices. The reference
backend is portable and simple but dequantizes on every forward. The CUDA
`int8_gemm` backend keeps weights integer, quantizes activations per token,
uses integer accumulation, and safely falls back for unsupported devices and
small matrices.

The important engineering lesson is that removing weight dequantization does
not guarantee lower latency: kernel launch count, activation conversion, and
matrix shape determine whether integer arithmetic wins. The RTX 3050 evidence
keeps this backend experimental and opt-in.

The next decision is whether to fuse activation quantization with projection,
adopt a mature int8 runtime, or move the comparison to larger batches where
GEMM launch overhead can be amortized. None should be promoted without
correctness, memory, and end-to-end serving evidence.
