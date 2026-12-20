"""NanoServe: LLM serving engine with modern inference optimizations.

This package implements:
- Paged KV cache (PagedAttention)
- Continuous batching
- Prefix caching
- Speculative decoding
- Custom Triton kernels
"""

__version__ = "0.1.0"
__author__ = "NanoServe Contributors"
__license__ = "MIT"

from .cache import CacheCapacityError, KVCacheConfig, PagedKVCache
from .engine import (
    EngineStepResult,
    HuggingFaceBackend,
    ModelBatchItem,
    PrefillDecodeScheduler,
    RequestPhase,
)
from .scheduler import ContinuousBatchScheduler, SequenceSnapshot, SequenceStatus
from .quantization import QuantizationConfig, QuantizationStats, QuantizedLinear, quantize_model

__all__ = [
    "CacheCapacityError",
    "ContinuousBatchScheduler",
    "EngineStepResult",
    "HuggingFaceBackend",
    "KVCacheConfig",
    "ModelBatchItem",
    "PagedKVCache",
    "PrefillDecodeScheduler",
    "RequestPhase",
    "SequenceSnapshot",
    "SequenceStatus",
    "QuantizationConfig",
    "QuantizationStats",
    "QuantizedLinear",
    "quantize_model",
]
# from .scheduler import ContinuousBatchScheduler
# from .sampling import Sampler
# from .api import serve
