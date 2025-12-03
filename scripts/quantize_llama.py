#!/usr/bin/env python
"""Quantize Llama-3.2-1B-Instruct linear layers with Triton INT4 kernels."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from edlm_quant.layers import KernelConfig, quantize_linear_module
from edlm_quant.quantization import QuantizationConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize Llama linear layers.")
    parser.add_argument(
        "--model",
        default="unsloth/Llama-3.2-1B-Instruct",
        help="HF model id or local path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("llama-3.2-1b-int4.pt"),
        help="Where to store the quantized checkpoint.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device to place the model on.",
    )
    parser.add_argument(
        "--block-cols",
        type=int,
        default=128,
        help="Quantization kernel block width.",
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

    qconfig = QuantizationConfig(block_cols=args.block_cols)
    model = quantize_linear_module(model, qconfig=qconfig, kernel_cfg=KernelConfig())
    checkpoint = {
        "model_name": args.model,
        "quantization": {
            "n_bits": 4,
            "scheme": "rowwise_symmetric",
            "block_cols": args.block_cols,
        },
        "state_dict": model.state_dict(),
        "tokenizer": tokenizer.name_or_path,
    }
    torch.save(checkpoint, args.output)
    print(f"Saved quantized checkpoint to {args.output}")


if __name__ == "__main__":
    main()

