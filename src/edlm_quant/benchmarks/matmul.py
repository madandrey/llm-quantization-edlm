"""
Throughput comparison between bf16@bf16 and bf16@int4 matmuls.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import torch

from ..quantization import quantize_weights
from ..triton_kernels.matmul import bf16_int4_gemm


@dataclass
class MatmulBenchmarkResult:
    seq_len: int
    in_features: int
    out_features: int
    ms_bf16: float
    ms_int4: float

    @property
    def speedup(self) -> float:
        return self.ms_bf16 / self.ms_int4 if self.ms_int4 > 0 else float("inf")

    @property
    def throughput_bf16(self) -> float:
        return (self.seq_len * self.out_features) / (self.ms_bf16 / 1e3)

    @property
    def throughput_int4(self) -> float:
        return (self.seq_len * self.out_features) / (self.ms_int4 / 1e3)


def _measure_latency_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    end = time.perf_counter()
    return (end - start) * 1000.0 / iters


LLAMA_LINEAR_SHAPES: Dict[str, Tuple[int, int]] = {
    "attn_qkv": (2048, 2048),
    "attn_o": (2048, 2048),
    "mlp_gate": (8192, 2048),
    "mlp_up": (8192, 2048),
    "mlp_down": (2048, 8192),
}


def benchmark_matmul_suite(
    *,
    seq_lengths: Sequence[int] = (128, 512, 2048),
    device: str = "cuda",
) -> List[MatmulBenchmarkResult]:
    """
    Run bf16 vs int4 matmul benchmarks for representative Llama layers.
    """

    device_obj = torch.device(device)
    if device_obj.type != "cuda":
        raise ValueError("Benchmarks require a CUDA device")

    results: List[MatmulBenchmarkResult] = []
    torch.manual_seed(0)
    for name, (out_features, in_features) in LLAMA_LINEAR_SHAPES.items():
        weight = torch.randn(
            out_features,
            in_features,
            dtype=torch.float16,
            device=device_obj,
        )
        qweight = quantize_weights(weight)

        for seq_len in seq_lengths:
            activations = torch.randn(
                seq_len,
                in_features,
                dtype=torch.bfloat16,
                device=device_obj,
            )

            def run_bf16():
                torch.matmul(
                    activations.to(torch.float16),
                    weight.t().contiguous(),
                )

            def run_int4():
                bf16_int4_gemm(
                    activations, qweight.packed_weight, qweight.scales
                )

            ms_bf16 = _measure_latency_ms(run_bf16)
            ms_int4 = _measure_latency_ms(run_int4)
            results.append(
                MatmulBenchmarkResult(
                    seq_len=seq_len,
                    in_features=in_features,
                    out_features=out_features,
                    ms_bf16=ms_bf16,
                    ms_int4=ms_int4,
                )
            )
    return results


__all__ = ["MatmulBenchmarkResult", "benchmark_matmul_suite"]

