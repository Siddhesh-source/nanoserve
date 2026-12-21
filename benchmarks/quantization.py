"""Compare floating-point and portable weight-only int8 inference."""

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List

import torch
from torch.nn import functional as F

from nanoserve.model import Model, load_model
from nanoserve.quantization import QuantizedLinear, quantize_model

CALIBRATION_TEXTS = (
    "Explain why a cache improves repeated computation.",
    "A compiler translates source code into instructions for a machine.",
    "Reliable software is tested at unit, integration, and system boundaries.",
    "The quick brown fox jumps over the lazy dog.",
)


def _storage_bytes(model: Model) -> int:
    """Count parameter and buffer storage bytes, including quantized buffers."""
    return sum(t.numel() * t.element_size() for t in model.model.parameters()) + sum(
        t.numel() * t.element_size() for t in model.model.buffers()
    )


def _set_backend(model: Model, backend: str) -> None:
    """Switch all quantized linear layers to one execution backend."""
    for module in model.model.modules():
        if isinstance(module, QuantizedLinear):
            module.set_backend(backend)


@torch.no_grad()
def _quality(model: Model, texts: Iterable[str]) -> float:
    """Calculate perplexity on the fixed calibration text set."""
    total_loss = 0.0
    total_tokens = 0
    for text in texts:
        input_ids = model.encode(text)
        logits = model.forward(input_ids)
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            input_ids[:, 1:].reshape(-1),
            reduction="sum",
        )
        total_loss += float(loss)
        total_tokens += input_ids.shape[1] - 1
    return math.exp(total_loss / total_tokens)


@torch.no_grad()
def _latency_ms(model: Model, input_ids: torch.Tensor, warmups: int, repetitions: int) -> float:
    """Return median full-forward latency in milliseconds."""
    for _ in range(warmups):
        model.forward(input_ids)
    timings: List[float] = []
    for _ in range(repetitions):
        if input_ids.is_cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        model.forward(input_ids)
        if input_ids.is_cuda:
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - started) * 1000.0)
    return float(torch.tensor(timings).median())


def run(
    model_name: str,
    output: Path,
    device: str = "cuda",
    warmups: int = 2,
    repetitions: int = 5,
    sequence_length: int = 128,
) -> Path:
    """Run the quantization comparison and write a CSV report."""
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = load_model(model_name, device=device, dtype=dtype)
    input_ids = model.encode(CALIBRATION_TEXTS[0])
    input_ids = input_ids.repeat(1, math.ceil(sequence_length / input_ids.shape[1]))[
        :, :sequence_length
    ]
    rows: List[Dict[str, float | int | str]] = []

    baseline_bytes = _storage_bytes(model)
    baseline_quality = _quality(model, CALIBRATION_TEXTS)
    baseline_latency = _latency_ms(model, input_ids, warmups, repetitions)
    rows.append(
        {
            "variant": "floating_point",
            "parameter_bytes": baseline_bytes,
            "calibration_perplexity": baseline_quality,
            "median_forward_ms": baseline_latency,
            "throughput_forward_per_second": 1000.0 / baseline_latency,
            "layers_quantized": 0,
            "compression_ratio": 1.0,
        }
    )

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    stats = quantize_model(model.model)
    quantized_bytes = _storage_bytes(model)
    quantized_quality = _quality(model, CALIBRATION_TEXTS)
    quantized_latency = _latency_ms(model, input_ids, warmups, repetitions)
    rows.append(
        {
            "variant": "portable_int8_weight_only",
            "parameter_bytes": quantized_bytes,
            "calibration_perplexity": quantized_quality,
            "median_forward_ms": quantized_latency,
            "throughput_forward_per_second": 1000.0 / quantized_latency,
            "layers_quantized": stats.layers_quantized,
            "compression_ratio": baseline_bytes / quantized_bytes,
        }
    )

    _set_backend(model, "int8_gemm")
    fused_bytes = _storage_bytes(model)
    fused_quality = _quality(model, CALIBRATION_TEXTS)
    fused_latency = _latency_ms(model, input_ids, warmups, repetitions)
    rows.append(
        {
            "variant": "cuda_int8_gemm",
            "parameter_bytes": fused_bytes,
            "calibration_perplexity": fused_quality,
            "median_forward_ms": fused_latency,
            "throughput_forward_per_second": 1000.0 / fused_latency,
            "layers_quantized": stats.layers_quantized,
            "compression_ratio": baseline_bytes / fused_bytes,
        }
    )

    _set_backend(model, "bitsandbytes")
    bnb_bytes = _storage_bytes(model)
    bnb_quality = _quality(model, CALIBRATION_TEXTS)
    bnb_latency = _latency_ms(model, input_ids, warmups, repetitions)
    rows.append(
        {
            "variant": "bitsandbytes_int8",
            "parameter_bytes": bnb_bytes,
            "calibration_perplexity": bnb_quality,
            "median_forward_ms": bnb_latency,
            "throughput_forward_per_second": 1000.0 / bnb_latency,
            "layers_quantized": stats.layers_quantized,
            "compression_ratio": baseline_bytes / bnb_bytes,
        }
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    """Parse command-line options and run the comparison."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--output", type=Path, default=Path("results/quantization.csv"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--sequence-length", type=int, default=128)
    args = parser.parse_args()
    print(
        run(
            args.model,
            args.output,
            args.device,
            args.warmups,
            args.repetitions,
            args.sequence_length,
        )
    )


if __name__ == "__main__":
    main()
