"""
Triton kernels for row-wise symmetric fp16 -> int4 quantization.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl


def _check_device(tensor: torch.Tensor) -> None:
    if tensor.device.type != "cuda":
        raise ValueError("Quantization kernels require CUDA tensors")


@triton.jit
def _quantize_pack_kernel(
    weight_ptr,
    packed_ptr,
    scale_ptr,
    stride_wm,
    stride_wn,
    stride_pm,
    stride_pn,
    stride_sm,
    M: tl.constexpr,
    N: tl.constexpr,
    NUM_TILES: tl.constexpr,
    PACK_COLS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Quantize one row of fp16 weights into symmetric int4 and pack into int8."""
    row_id = tl.program_id(0)
    row_weight_ptr = weight_ptr + row_id * stride_wm
    row_packed_ptr = packed_ptr + row_id * stride_pm
    row_scale_ptr = scale_ptr + row_id * stride_sm

    # Pass 1: compute per-row max(|w|)
    max_abs = tl.zeros((), dtype=tl.float32)
    for tile_id in range(0, NUM_TILES):
        col_start = tile_id * BLOCK_N
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(
            row_weight_ptr + cols * stride_wn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        abs_vals = tl.abs(vals)
        block_max = tl.max(tl.where(mask, abs_vals, 0.0), axis=0)
        max_abs = tl.maximum(max_abs, block_max)

    scale = max_abs / 7.0
    scale = tl.where(scale < EPS, 1.0, scale)
    inv_scale = 1.0 / scale

    # Pass 2: quantize and pack
    for tile_id in range(0, NUM_TILES):
        col_start = tile_id * BLOCK_N
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(
            row_weight_ptr + cols * stride_wn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        q = tl.round(vals * inv_scale) + 8.0
        q = tl.clamp(q, 0, 15)
        q = tl.where(mask, q, 0.0)

        # reshape into pairs of 2 columns => 1 byte (PACK_FACTOR = 2)
        pack_block = BLOCK_N // 2
        q_reshaped = tl.reshape(q, (pack_block, 2))
        packed = q_reshaped[:, 0].to(tl.int32) | (
            q_reshaped[:, 1].to(tl.int32) << 4
        )
        packed = packed.to(tl.int8)

        pack_cols = tile_id * pack_block + tl.arange(0, pack_block)
        pack_mask = pack_cols < PACK_COLS
        tl.store(
            row_packed_ptr + pack_cols * stride_pn,
            packed,
            mask=pack_mask,
        )

    tl.store(row_scale_ptr, scale.to(tl.float16))


def quantize_fp16_to_int4(
    weights: torch.Tensor,
    *,
    block_cols: int = 128,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize a 2D fp16 tensor into packed int4 weights + row-wise scales.

    Args:
        weights: [out_features, in_features] fp16 tensor on CUDA.
        block_cols: Triton block width for the quantization kernel.
        eps: Minimum scale to avoid division by zero.

    Returns:
        packed_weights (int8) with shape [out_features, ceil(in_features / 2)],
        scales (fp16) with shape [out_features].
    """

    if weights.ndim != 2:
        raise ValueError("weights must be 2D [out_features, in_features]")
    if weights.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("weights must be fp16/bf16")
    _check_device(weights)

    out_features, in_features = weights.shape
    if block_cols % 2 != 0:
        raise ValueError("block_cols must be divisible by 2")
    pack_cols = (in_features + 1) // 2
    num_tiles = (in_features + block_cols - 1) // block_cols

    packed = torch.empty(
        (out_features, pack_cols),
        dtype=torch.int8,
        device=weights.device,
    )
    scales = torch.empty(
        (out_features,),
        dtype=torch.float16,
        device=weights.device,
    )

    weight_fp16 = weights.to(torch.float16).contiguous()
    grid = (out_features,)
    _quantize_pack_kernel[grid](
        weight_fp16,
        packed,
        scales,
        weight_fp16.stride(0),
        weight_fp16.stride(1),
        packed.stride(0),
        packed.stride(1),
        scales.stride(0),
        M=out_features,
        N=in_features,
        NUM_TILES=num_tiles,
        PACK_COLS=pack_cols,
        EPS=eps,
        BLOCK_N=block_cols,
        num_warps=4,
        num_stages=2,
    )

    return packed, scales


__all__ = ["quantize_fp16_to_int4"]

