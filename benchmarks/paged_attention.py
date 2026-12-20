"""Microbenchmark direct paged attention against compact dense attention."""

import argparse
import csv
import time
from pathlib import Path

import torch

from nanoserve.paged_attention import paged_decode_attention


def run(device: str, output_dir: Path, seed: int = 42) -> Path:
    """Run the reference attention comparison and write a CSV result."""

    torch.manual_seed(seed)
    resolved_device = torch.device(device)
    rows = []
    for batch_size in (1, 4, 16, 32):
        block_size = 16
        sequence_length = 127
        heads = 8
        head_dim = 32
        key_blocks = torch.randn(
            batch_size,
            (sequence_length + block_size - 1) // block_size,
            block_size,
            heads,
            head_dim,
            device=resolved_device,
        )
        value_blocks = torch.randn_like(key_blocks)
        query = torch.randn(batch_size, heads, 1, head_dim, device=resolved_device)
        lengths = (sequence_length,) * batch_size
        for _ in range(5):
            paged_decode_attention(query, key_blocks, value_blocks, lengths, block_size)
        if resolved_device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            paged_decode_attention(query, key_blocks, value_blocks, lengths, block_size)
        if resolved_device.type == "cuda":
            torch.cuda.synchronize()
        paged_ms = (time.perf_counter() - start) * 1000 / 10

        for _ in range(5):
            paged_decode_attention(
                query, key_blocks, value_blocks, lengths, block_size, use_sdpa=True
            )
        if resolved_device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            paged_decode_attention(
                query, key_blocks, value_blocks, lengths, block_size, use_sdpa=True
            )
        if resolved_device.type == "cuda":
            torch.cuda.synchronize()
        vectorized_ms = (time.perf_counter() - start) * 1000 / 10

        triton_ms = None
        if resolved_device.type == "cuda":
            for _ in range(5):
                paged_decode_attention(
                    query, key_blocks, value_blocks, lengths, block_size, use_triton=True
                )
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                paged_decode_attention(
                    query, key_blocks, value_blocks, lengths, block_size, use_triton=True
                )
            torch.cuda.synchronize()
            triton_ms = (time.perf_counter() - start) * 1000 / 10

        compact_keys = key_blocks.reshape(batch_size, -1, heads, head_dim)[:, :sequence_length]
        compact_values = value_blocks.reshape(batch_size, -1, heads, head_dim)[:, :sequence_length]
        compact_keys = compact_keys.transpose(1, 2)
        compact_values = compact_values.transpose(1, 2)
        start = time.perf_counter()
        for _ in range(10):
            scores = torch.matmul(query, compact_keys.transpose(-1, -2)) / head_dim**0.5
            torch.matmul(torch.softmax(scores, dim=-1), compact_values)
        if resolved_device.type == "cuda":
            torch.cuda.synchronize()
        compact_ms = (time.perf_counter() - start) * 1000 / 10
        rows.append(
            {
                "batch_size": batch_size,
                "sequence_length": sequence_length,
                "device": str(resolved_device),
                "paged_ms": paged_ms,
                "vectorized_ms": vectorized_ms,
                "triton_ms": triton_ms,
                "compact_ms": compact_ms,
                "paged_memory_bytes": key_blocks.numel() * key_blocks.element_size() * 2,
                "compact_memory_bytes": compact_keys.numel() * compact_keys.element_size() * 2,
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "paged_attention_reference.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    """Parse command-line arguments and run the benchmark."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(run(args.device, args.output_dir))


if __name__ == "__main__":
    main()
