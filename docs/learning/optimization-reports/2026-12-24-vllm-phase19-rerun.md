# Optimization gate: Phase 19 CUDA metric rerun

## Target and result

Target: NanoServe should reach 50–70% of vLLM throughput on the same GPU and
workload. The Phase 19 vectorized mask change was expected to reduce decode
control overhead.

Kaggle Tesla T4 medians from three repetitions:

| Concurrency | NanoServe | vLLM | Ratio | Target status |
|---:|---:|---:|---:|:---|
| 1 | 29.50 tok/s | 39.79 tok/s | 74.1% | met |
| 4 | 59.80 tok/s | 131.30 tok/s | 45.5% | missed |
| 16 | 118.48 tok/s | 329.60 tok/s | 35.9% | missed |
| 32 | 138.42 tok/s | 433.53 tok/s | 31.9% | missed |

## Interpretation

The microbenchmark improvement does not materially change end-to-end
throughput. The remaining gap grows with concurrency, which points to model
decode batching, per-request cache/past handling, or backend launch overhead.
No claim is made that the target is complete.

## Promotion decision

Keep vectorized mask construction. Do not treat it as the main serving
optimization. Keep issue #79 open and move the optimization loop to a profiled
high-concurrency decode path.

## Next experiment

Add synchronized stage attribution to the same comparison harness, separating
prefill, decode model forward, cache reconstruction/write, sampling, and
scheduler control. Optimize the largest measured stage and rerun the identical
matrix before changing the serving default.
