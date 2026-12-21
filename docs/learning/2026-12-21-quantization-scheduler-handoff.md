# Learning Handoff: Scheduler-integrated quantization

The real scheduler benchmark closes the gap between a kernel benchmark and a
serving claim. A backend can win full-forward aggregate throughput yet lose
once KV writes, decode, request timing, and lifecycle cleanup are included.

The tested quantized paths all preserve memory and clean up correctly. None
beats fp16 on the declared scheduler workload. The next ownership task is to
test realistic arrivals, cancellation, and longer output streams before making
any serving-default decision.
