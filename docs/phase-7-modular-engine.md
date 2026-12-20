# Phase 7: Modular inference engine

## Problem

Before this phase, `nanoserve/engine.py` contained 811 lines covering shared
request types, Hugging Face execution, GPT-NeoX compatibility, paged-cache
materialization, scheduler lifecycle, cleanup, and latency metrics. A change to
one concern required loading and testing all of the others, which made failures
harder to localize.

## Decision

Use a compatibility-preserving strangler migration. The old public import path
`nanoserve.engine` remains valid, but it is now a package with narrow modules:

```text
nanoserve/engine/
├── __init__.py    stable public re-exports
├── types.py       phases, batch items, backend protocol, request state
├── backend.py     Hugging Face and GPT-NeoX model execution
└── scheduler.py   admission, phases, cleanup, metrics
```

The scheduler depends on the backend protocol, not on Hugging Face classes. The
backend depends on cache and attention interfaces, not on HTTP request objects.
This keeps the request lifecycle and model-family compatibility surfaces
testable in isolation.

## Compatibility contract

Existing imports continue to work:

```python
from nanoserve.engine import HuggingFaceBackend, PrefillDecodeScheduler
```

The package initializer re-exports the same public engine symbols. A regression
test asserts that those symbols are backed by the intended modules, preventing
the compatibility layer from silently becoming another monolith.

## Verification

- Python 3.10: Black, strict flake8, mypy, and `152 passed, 4 skipped`.
- Python 3.11: Black, strict flake8, mypy, and `152 passed, 4 skipped`.
- RTX 3050: two variable-length GPT-NeoX requests over three decode steps,
  token-for-token match with Hugging Face.

## Deliberate non-goals

This phase does not change scheduling policy, cache layout, model outputs, or
HTTP behavior. Architecture-specific adapters beyond GPT-NeoX remain future
work. The goal is to make those future changes smaller and independently
verifiable before adding behavior.
