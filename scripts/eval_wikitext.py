#!/usr/bin/env python
"""Evaluate perplexity for (quantized) Llama-3.2-1B-Instruct on WikiText-2."""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from edlm_quant.benchmarks import evaluate_perplexity
from edlm_quant.layers import KernelConfig, quantize_linear_module
from edlm_quant.quantization import QuantizationConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WikiText-2 perplexity runner.")
    parser.add_argument(
        "--model",
        default="unsloth/Llama-3.2-1B-Instruct",
        help="HF model id or local path.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device (default: cuda)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=512,
        help="Sequence length for evaluation windows.",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Limit number of WikiText documents for quick experiments.",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Quantize linear layers before evaluation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map=None,
    ).to(args.device)

    if args.quantize:
        model = quantize_linear_module(
            model,
            qconfig=QuantizationConfig(),
            kernel_cfg=KernelConfig(),
        )

    ppl_result = evaluate_perplexity(
        model,
        tokenizer,
        seq_len=args.seq_len,
        max_docs=args.max_docs,
    )
    variant = "INT4" if args.quantize else "BF16"
    print(
        f"{variant} perplexity: {ppl_result.ppl:.3f} "
        f"(loss={ppl_result.loss:.4f}, tokens={ppl_result.tokens})"
    )


if __name__ == "__main__":
    main()

