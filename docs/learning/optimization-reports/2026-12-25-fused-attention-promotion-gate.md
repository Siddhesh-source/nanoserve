# Optimization gate: fused-attention promotion lane

## Target and baseline

The target is an end-to-end direct block-aware decode path that beats generic
Hugging Face decoding while preserving exact tokens. The preceding real local
smoke showed direct SDPA was slower and Triton could not run because the
dependency was absent.

## Root cause and implementation

The blocker was operability, not an unmeasured performance opportunity:
`use_direct_triton=True` failed only after model execution reached the kernel.
The phase adds an executable environment probe and constructor-level fail-fast
validation. The probe is intentionally read-only and returns JSON suitable for
CI/Kaggle preflight logs.

## Evidence

```json
{
  "torch_version": "2.7.1+cu118",
  "cuda_available": true,
  "gpu_name": "NVIDIA GeForce RTX 3050 A Laptop GPU",
  "triton_installed": false,
  "supported_fused_gate": false
}
```

The optional direct Triton path therefore cannot be benchmarked locally. The
portable suite is green: 259 passed, 7 skipped, 90.62% coverage. No remote GPU
run was launched because the dependency preflight fails locally.

## Decision

**External-blocker gate passed; performance promotion remains blocked.** The
next owner/action is to provide a supported Linux x86_64 environment with the
declared `nanoserve[triton]` extra, run the existing Triton parity suite, then
run the direct end-to-end matrix. Until that preflight is green, another Kaggle
submission would be exploration rather than promotion evidence.
