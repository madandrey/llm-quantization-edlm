"""Benchmark utilities for throughput and perplexity tracking."""

from .matmul import MatmulBenchmarkResult, benchmark_matmul_suite
from .perplexity import evaluate_perplexity

__all__ = ["MatmulBenchmarkResult", "benchmark_matmul_suite", "evaluate_perplexity"]

