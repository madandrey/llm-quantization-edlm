#!/usr/bin/env python
"""CLI for comparing bf16 and int4 matmul throughput."""

from __future__ import annotations

import argparse
from typing import Sequence

import torch

from edlm_quant.benchmarks import benchmark_matmul_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run bf16 vs int4 matmul benchmarks."
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device to run benchmarks on (default: cuda)",
    )
    parser.add_argument(
        "--seq-lengths",
        type=int,
        nargs="+",
        default=[128, 512, 2048],
        help="Token counts to benchmark.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = benchmark_matmul_suite(
        seq_lengths=tuple(args.seq_lengths),
        device=args.device,
    )
    header = (
        f"{'seq':>6} | {'in':>5} | {'out':>5} | "
        f"{'bf16 (ms)':>10} | {'int4 (ms)':>10} | {'speedup':>8}"
    )
    print(header)
    print("-" * len(header))
    for item in results:
        print(
            f"{item.seq_len:6d} | {item.in_features:5d} | {item.out_features:5d} | "
            f"{item.ms_bf16:10.2f} | {item.ms_int4:10.2f} | {item.speedup:8.2f}x"
        )


if __name__ == "__main__":
    main()

