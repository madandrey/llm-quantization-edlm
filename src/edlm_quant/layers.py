"""
nn.Module wrappers that use the Triton quantization + matmul kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import torch
import torch.nn as nn

from .quantization import QuantizedWeight, QuantizationConfig, quantize_weights
from .triton_kernels.matmul import bf16_int4_gemm


@dataclass
class KernelConfig:
    block_m: int = 64
    block_n: int = 64
    block_k: int = 128


class QuantizedLinear(nn.Module):
    """Drop-in replacement for nn.Linear that keeps INT4 weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        kernel_cfg: Optional[KernelConfig] = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.kernel_cfg = kernel_cfg or KernelConfig()

        self.register_buffer(
            "packed_weight",
            torch.empty(0, dtype=torch.int8),
            persistent=False,
        )
        self.register_buffer(
            "scales",
            torch.empty(0, dtype=torch.float16),
            persistent=False,
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def load_quantized_weight(self, qweight: QuantizedWeight) -> None:
        packed = qweight.packed_weight
        scales = qweight.scales
        if packed.device != scales.device:
            raise ValueError("Packed weight and scales must live on same device")
        if packed.device.type != "cuda":
            raise ValueError("QuantizedLinear requires CUDA tensors")
        if qweight.original_shape != (self.out_features, self.in_features):
            raise ValueError("Quantized weight shape mismatch")

        self._buffers["packed_weight"] = packed
        self._buffers["scales"] = scales

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.packed_weight.numel() == 0:
            raise RuntimeError("QuantizedLinear weights are not initialized")
        if x.device.type != "cuda":
            raise ValueError("QuantizedLinear expects CUDA activations")

        orig_dtype = x.dtype
        orig_shape = x.shape[:-1]
        x_mat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)

        out = bf16_int4_gemm(
            x_mat,
            self.packed_weight,
            self.scales,
            block_m=self.kernel_cfg.block_m,
            block_n=self.kernel_cfg.block_n,
            block_k=self.kernel_cfg.block_k,
        )
        out = out.reshape(*orig_shape, self.out_features)
        if self.bias is not None:
            out = out + self.bias
        return out.to(orig_dtype)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        qconfig: Optional[QuantizationConfig] = None,
        kernel_cfg: Optional[KernelConfig] = None,
    ) -> "QuantizedLinear":
        if linear.weight.device.type != "cuda":
            raise ValueError("Linear weights must be moved to CUDA before quantization")
        q_mod = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            kernel_cfg=kernel_cfg,
        ).to(linear.weight.device)
        qweight = quantize_weights(linear.weight, config=qconfig)
        q_mod.load_quantized_weight(qweight)
        if linear.bias is not None:
            q_mod.bias.data.copy_(linear.bias.data)
        return q_mod


def quantize_linear_module(
    module: nn.Module,
    *,
    qconfig: Optional[QuantizationConfig] = None,
    kernel_cfg: Optional[KernelConfig] = None,
    skip_names: Optional[Sequence[str]] = None,
) -> nn.Module:
    """
    Recursively replace nn.Linear modules with QuantizedLinear counterparts.
    """

    skip = set(skip_names or [])

    for name, child in list(module.named_children()):
        full_name = name
        if isinstance(child, nn.Linear) and full_name not in skip:
            setattr(
                module,
                name,
                QuantizedLinear.from_linear(
                    child, qconfig=qconfig, kernel_cfg=kernel_cfg
                ),
            )
        else:
            quantize_linear_module(
                child,
                qconfig=qconfig,
                kernel_cfg=kernel_cfg,
                skip_names=skip,
            )
    return module


__all__ = ["QuantizedLinear", "quantize_linear_module", "KernelConfig"]

