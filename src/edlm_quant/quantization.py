"""
High-level helpers around the Triton quantization kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from .triton_kernels.quantize import quantize_fp16_to_int4


@dataclass
class QuantizationConfig:
    block_cols: int = 128
    eps: float = 1e-6


@dataclass
class QuantizedWeight:
    packed_weight: torch.Tensor
    scales: torch.Tensor
    original_shape: Tuple[int, int]

    def dequantize(self) -> torch.Tensor:
        """Convert back to fp16 for sanity checks."""
        out_features, in_features = self.original_shape
        pack_cols = (in_features + 1) // 2
        packed = self.packed_weight
        if packed.shape != (out_features, pack_cols):
            raise ValueError("Packed weight shape mismatch")

        device = packed.device
        packed = packed.to(torch.int32)
        lo = packed & 0xF
        hi = (packed >> 4) & 0xF

        vals = torch.stack([lo, hi], dim=-1).reshape(
            out_features, -1
        )
        vals = vals[:, :in_features]
        vals = vals.to(torch.float32) - 8.0
        scales = self.scales.to(torch.float32).unsqueeze(-1)
        dequant = vals * scales
        return dequant.to(torch.float16)


def quantize_weights(
    weight: torch.Tensor,
    config: Optional[QuantizationConfig] = None,
) -> QuantizedWeight:
    """
    Quantize fp16 weights using the Triton kernel and return a lightweight wrapper.
    """

    if weight.ndim != 2:
        raise ValueError("weight must be 2D [out_features, in_features]")
    if weight.device.type != "cuda":
        raise ValueError("weight must live on CUDA device")
    if weight.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("weight must be fp16/bf16")

    cfg = config or QuantizationConfig()
    packed, scales = quantize_fp16_to_int4(
        weight, block_cols=cfg.block_cols, eps=cfg.eps
    )
    return QuantizedWeight(
        packed_weight=packed,
        scales=scales,
        original_shape=tuple(weight.shape),
    )


__all__ = ["QuantizedWeight", "QuantizationConfig", "quantize_weights"]

