# Learning Handoff: Int8 batch scaling

The batch matrix shows why inference optimization must distinguish latency per
request from aggregate throughput. Bitsandbytes is slower for one request but
faster in aggregate at batch 16 because fixed layer overhead is amortized.

This is still a prefill proxy. Independent ownership requires understanding
how the scheduler forms batches, how KV-cache allocation changes memory, and
whether a throughput gain worsens TTFT or cancellation cleanup. The next
assessment should use the real scheduler rather than another isolated matrix.
