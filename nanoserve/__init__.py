"""NanoServe: A production-grade LLM serving engine built from scratch.

This package implements modern inference optimizations including:
- Paged KV cache (PagedAttention)
- Continuous batching
- Prefix caching
- Speculative decoding
- Custom Triton kernels

Built for educational purposes and to demonstrate deep understanding
of LLM inference internals.
"""

__version__ = "0.1.0"
__author__ = "NanoServe Contributors"
__license__ = "MIT"

# Core components will be imported here as they're implemented
# from .model import Model
# from .cache import PagedKVCache
# from .scheduler import ContinuousBatchScheduler
# from .sampling import Sampler
# from .api import serve
