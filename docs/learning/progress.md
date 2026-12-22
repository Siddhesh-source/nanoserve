# Learning Progress

| Concept | Phase | State | Evidence | Next action |
|---|---|---|---|---|
| Post-implementation critic review | Quality workflow | Understood | Adaptive critic report: PASS WITH OPEN FOLLOW-UP | Repeat after optimization gate |
| Optimization loop and promotion gates | Quality workflow | Demonstrated through assessment | Adaptive gate tested insertion, fair, and adaptive strategies; plateau recorded | Repeat on TinyLlama with threshold sweep |
| Workload-aware threshold selection | Adaptive prefill | Demonstrated through assessment | TinyLlama RTX 3050 sweep at thresholds 4/8/16 completed | Evaluate live queue/SLO-based selection at 1/4/16/32 concurrency |
| Weight-only quantization | V1 model optimization | Currently learning | 9 unit tests, full suite, and TinyLlama RTX 3050 storage/quality/latency run | Learn fused int8 GEMM and calibration-aware quantization |
| Fused CUDA int8 GEMM | Quantized execution optimization | Currently learning | CUDA parity/fallback tests and RTX 3050 short/128-token comparison | Evaluate kernel fusion, mature runtimes, and larger-batch serving evidence |
| bitsandbytes int8 backend | Quantized execution optimization | Currently learning | 13 CUDA tests and TinyLlama RTX 3050 comparison | Evaluate larger-batch serving or reduce per-layer launch count |
| Int8 batch scaling | Quantized serving optimization | Currently learning | TinyLlama RTX 3050 batch 1/4/16 prefill-proxy matrix; bitsandbytes +30.9% aggregate at batch 16 | Run scheduler-integrated SLO and cancellation benchmark |
| Scheduler-integrated quantization | Quantized serving optimization | Currently learning | Real scheduler/KV matrix at concurrency 1/4/16; all cleanup checks pass; no throughput promotion | Test realistic arrivals, cancellation, and longer outputs |
| Quantized serving stress | Quantized serving optimization | Currently learning | Corrected RTX 3050 arrival/cancellation matrix at concurrency 4/16; all lifecycle cleanup checks pass; native GEMM is a follow-up candidate only | Repeat with longer outputs, realistic arrivals, and profiler attribution |
| Quantized optimization gate | Quantized serving optimization | Currently learning | Stage profile completed; direct decode, batched past, and dequantized-weight cache candidates rejected with measured evidence | Investigate fused small-batch quantized decode kernels |
| NanoServe versus vLLM benchmark | Impressive serving evaluation | Currently learning | Isolated optional comparison harness implemented; local NanoServe smoke passes; vLLM Linux CUDA run pending | Execute the identical matrix on Kaggle T4 and analyze the gap |
