# Learning Handoff: bitsandbytes int8 backend

bitsandbytes is now an optional execution backend, not a default dependency.
NanoServe imports it lazily and falls back to the portable reference path when
CUDA or the package is unavailable.

The benchmark demonstrates an important serving lesson: a mature low-level
kernel library can still lose end-to-end when a model invokes many small
operations. The correct next step is to reduce operation count or measure a
workload large enough to amortize launches, not to infer a win from a single
kernel's reputation.
