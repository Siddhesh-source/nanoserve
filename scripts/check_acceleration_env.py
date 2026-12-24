"""Report whether the optional fused attention environment is runnable."""

import importlib.util
import json
from typing import Any, Dict

import torch


def inspect_environment() -> Dict[str, Any]:
    """Return deterministic CUDA and Triton capability information."""

    cuda_available = torch.cuda.is_available()
    return {
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count() if cuda_available else 0,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "triton_installed": importlib.util.find_spec("triton") is not None,
        "supported_fused_gate": bool(
            cuda_available
            and importlib.util.find_spec("triton") is not None
            and torch.cuda.device_count() > 0
        ),
    }


def main() -> None:
    """Print the accelerator gate as JSON and return a shell-friendly status."""

    result = inspect_environment()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["supported_fused_gate"] else 2)


if __name__ == "__main__":
    main()
