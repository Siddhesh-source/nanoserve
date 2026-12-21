"""Measure quantized backend scaling under concurrent prefill-shaped batches."""

import argparse
import csv
import importlib.util
import math
import time
from pathlib import Path
from typing import Dict, List

import torch

from nanoserve.model import Model, load_model
from nanoserve.quantization import QuantizedLinear, quantize_model

CALIBRATION_TEXTS = (
    "Explain why a cache improves repeated computation.",
    "A compiler translates source code into instructions for a machine.",
    "Reliable software is tested at unit, integration, and system boundaries.",
    "The quick brown fox jumps over the lazy dog.",
)


def _storage_bytes(model: Model) -> int:
    """Count parameter and buffer storage bytes."""
    return sum(t.numel() * t.element_size() for t in model.model.parameters()) + sum(
        t.numel() * t.element_size() for t in model.model.buffers()
    )


def _set_backend(model: Model, backend: str) -> None:
    """Switch every quantized linear layer to one backend."""
    for module in model.model.modules():
        if isinstance(module, QuantizedLinear):
            module.set_backend(backend)


@torch.no_grad()
def _perplexity(model: Model) -> float:
    """Calculate the fixed calibration-set perplexity proxy."""
    total_loss = 0.0
    total_tokens = 0
    for text in CALIBRATION_TEXTS:
        input_ids = model.encode(text)
        logits = model.forward(input_ids)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            input_ids[:, 1:].reshape(-1),
            reduction="sum",
        )
        total_loss += float(loss)
        total_tokens += input_ids.shape[1] - 1
    return math.exp(total_loss / total_tokens)


@torch.no_grad()
def _median_latency_ms(
    model: Model,
    input_ids: torch.Tensor,
    warmups: int,
    repetitions: int,
) -> float:
    """Measure synchronized full-forward latency."""
    for _ in range(warmups):
        model.forward(input_ids)
    timings: List[float] = []
    for _ in range(repetitions):
        torch.cuda.synchronize()
        started = time.perf_counter()
        model.forward(input_ids)
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - started) * 1000.0)
    return float(torch.tensor(timings).median())


def run(
    model_name: str,
    output: Path,
    sequence_length: int = 128,
    warmups: int = 1,
    repetitions: int = 3,
) -> Path:
    """Run the batch-size matrix on CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError("quantization batch benchmark requires CUDA")
    if importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError("install the optional quantization extra before this benchmark")

    model = load_model(model_name, device="cuda", dtype=torch.float16)
    seed = model.encode(CALIBRATION_TEXTS[0])
    seed = seed.repeat(1, math.ceil(sequence_length / seed.shape[1]))[:, :sequence_length]
    variants = ("floating_point", "portable_int8", "cuda_int8_gemm", "bitsandbytes_int8")
    rows: List[Dict[str, float | int | str]] = []
    stats = None
    perplexity: Dict[str, float] = {}

    for variant in variants:
        if variant == "portable_int8":
            stats = quantize_model(model.model)
        elif variant == "cuda_int8_gemm":
            _set_backend(model, "int8_gemm")
        elif variant == "bitsandbytes_int8":
            _set_backend(model, "bitsandbytes")
        if variant == "floating_point":
            storage = _storage_bytes(model)
            layers_quantized = 0
        else:
            storage = _storage_bytes(model)
            layers_quantized = stats.layers_quantized if stats is not None else 0
        perplexity[variant] = _perplexity(model)
        for batch_size in (1, 4, 16):
            input_ids = seed.repeat(batch_size, 1)
            torch.cuda.reset_peak_memory_stats()
            latency_ms = _median_latency_ms(model, input_ids, warmups, repetitions)
            aggregate = batch_size * sequence_length * 1000.0 / latency_ms
            rows.append(
                {
                    "variant": variant,
                    "batch_size": batch_size,
                    "sequence_length": sequence_length,
                    "median_forward_ms": latency_ms,
                    "aggregate_tokens_per_second": aggregate,
                    "per_sequence_tokens_per_second": aggregate / batch_size,
                    "parameter_bytes": storage,
                    "calibration_perplexity": perplexity[variant],
                    "layers_quantized": layers_quantized,
                    "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 1024**2,
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    """Parse options and execute the batch benchmark."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--output", type=Path, default=Path("results/quantization_batch.csv"))
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    print(run(args.model, args.output, args.sequence_length, args.warmups, args.repetitions))


if __name__ == "__main__":
    main()
