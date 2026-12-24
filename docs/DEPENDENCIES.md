# Dependency policy

NanoServe uses a tested dependency window rather than unconstrained lower
bounds. The lower-bound-only setup allowed CI to resolve a newer Transformers
release than the local development machine. That produced a real compatibility
failure in `HuggingFaceBackend._decode_direct`: CI's GPT-NeoX attention module
no longer exposed the private `_merge_heads` helper.

## Supported matrix

| Dependency | Tested version | Policy and reason |
| --- | ---: | --- |
| PyTorch | 2.7.1 | Runtime baseline. The local GPU uses the CUDA 11.8 wheel. |
| Transformers | 4.41.2 | Current GPT-NeoX adapter compatibility baseline. The adapter uses explicit tensor reshaping and signature checks for this API family. |
| FastAPI | 0.110.0 | API integration baseline. |
| Uvicorn | 0.28.0 | Server baseline paired with FastAPI 0.110.0. |
| Pydantic | 2.13.4 | FastAPI v2 validation baseline. |
| NumPy | 1.26.4 | Stable array baseline while PyTorch and benchmark dependencies remain on NumPy 1.x. |
| pytest | 9.0.2 | Test runner used by the local suite and CI. |
| pytest-asyncio | 0.21.1 | Async API test plugin used by the current test suite. |
| Black | 26.10.1 | Required formatter, line length 100. |
| flake8 | 6.1.0 | Required lint gate. |
| OpenAI | 2.37.0 | Official client used by API integration tests. |
| HTTPX | 0.28.1 | ASGI/API test transport baseline. |
| Triton | 3.3.1 | Linux x86_64 optional kernel dependency required by PyTorch 2.7.1. |

The complete direct-dependency pins are in [`constraints.txt`](../constraints.txt).
`requirements.txt` keeps compatible ranges and includes the constraints file,
so normal installs reproduce the tested matrix while retaining a clear upgrade
path.

## Installation

CPU/CI installation:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the local RTX 3050 with CUDA 11.8, install the official PyTorch CUDA wheel
first, then install the remaining requirements:

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

PyTorch publishes separate CPU and CUDA wheel indexes, so the project does not
hard-code a CUDA build into the portable requirements file. See the [official
PyTorch version matrix](https://pytorch.org/get-started/previous-versions/).

## Audit findings and upgrade rule

The previous declarations accepted any future Transformers release. That is
unsafe for this project because the direct GPT-NeoX path necessarily touches
model-internal layers. The failing CI symbol was `_merge_heads`, a private
helper removed by a newer Transformers implementation. The fix in
`nanoserve/engine.py` now performs the documented tensor layout conversion
directly, and the version window prevents another unreviewed API jump.

An upgrade is allowed only when all of these are recorded in the same change:

1. The official release notes or API documentation for the candidate version.
2. A compatibility note for model loading, rotary embeddings, cache objects,
   and output heads.
3. Local Black, flake8, full pytest, and the RTX 3050 model correctness result.
4. The supported Python 3.10 and 3.11 CI matrix result.

pytest's official documentation supports repository-level configuration and
the current 9.x API: [pytest documentation](https://docs.pytest.org/en/9.0.x/).
FastAPI's release notes are the source for server-framework changes:
[FastAPI release notes](https://fastapi.tiangolo.com/release-notes/).
Transformers API behavior is checked against the official
[Transformers documentation](https://huggingface.co/docs/transformers/index)
before changing the compatibility window.

## Coverage gate

The repository enforces a 90% package line-coverage threshold in both the local
`make coverage` target and CI. The threshold follows the existing pytest-cov
gate and excludes
only `nanoserve/triton_attention.py`, which is an optional Triton GPU kernel
with a separate GPU correctness gate. The two optional CUDA acceleration
methods in `quantization.py` are marked out of the portable CPU threshold;
their CUDA tests run when a CUDA environment and optional backend are present.
This keeps the reported number honest: CPU coverage measures the portable
serving core, while accelerator-specific behavior is validated by its own
environment-specific tests rather than being treated as executed locally.

## Fused-attention environment gate

Before running the opt-in direct Triton backend, probe the actual environment:

```bash
python scripts/check_acceleration_env.py
```

The command reports PyTorch, CUDA, GPU, and Triton availability as JSON. It
returns success only when CUDA and Triton are both available. On the current
Windows RTX 3050 environment it reports CUDA correctly but returns
`triton_installed: false`; this is an external dependency blocker, not a
backend correctness result. The direct backend raises an actionable error
instead of failing after model execution when `use_direct_triton=True` without
the optional dependency.
