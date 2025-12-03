"""
Triton kernels for bf16 @ int4 GEMM with on-the-fly dequantization.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl


def _check_cuda(tensor: torch.Tensor) -> None:
    if tensor.device.type != "cuda":
        raise ValueError("bf16_int4_gemm expects CUDA tensors")


@triton.jit
def _bf16_int4_kernel(
    a_ptr,
    packed_w_ptr,
    scale_ptr,
    out_ptr,
    stride_am,
    stride_ak,
    stride_pm,
    stride_pk,
    stride_sm,
    stride_cm,
    stride_cn,
    M,
    N,
    K,
    PACK_COLS,
    NUM_TILES_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    ZERO_POINT = 8.0

    for tile_k in range(0, NUM_TILES_K):
        k_start = tile_k * BLOCK_K
        k_idx = k_start + offs_k

        a_ptrs = (
            a_ptr
            + offs_m[:, None] * stride_am
            + k_idx[None, :] * stride_ak
        )
        a_mask = (offs_m[:, None] < M) & (k_idx[None, :] < K)
        a_block = tl.load(a_ptrs, mask=a_mask, other=0.0).to(tl.float32)

        pack_idx = k_idx // 2
        nibble_sel = (k_idx % 2).to(tl.int32)
        w_ptrs = (
            packed_w_ptr
            + offs_n[:, None] * stride_pm
            + pack_idx[None, :] * stride_pk
        )
        w_mask = (
            (offs_n[:, None] < N)
            & (pack_idx[None, :] < PACK_COLS)
            & (k_idx[None, :] < K)
        )
        packed_vals = tl.load(w_ptrs, mask=w_mask, other=0).to(tl.int32)
        low = packed_vals & 0x0F
        high = (packed_vals >> 4) & 0x0F
        nibble = tl.where(nibble_sel[None, :] == 0, low, high).to(
            tl.float32
        )
        nibble -= ZERO_POINT

        scales = tl.load(
            scale_ptr + offs_n, mask=offs_n < N, other=1.0
        ).to(tl.float32)
        scales = tl.reshape(scales, (BLOCK_N, 1))
        w_block = nibble * scales
        b_block = tl.trans(w_block)
        acc += tl.dot(a_block, b_block)

    out_ptrs = (
        out_ptr
        + offs_m[:, None] * stride_cm
        + offs_n[None, :] * stride_cn
    )
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc, mask=out_mask)


def bf16_int4_gemm(
    activations: torch.Tensor,
    packed_weights: torch.Tensor,
    scales: torch.Tensor,
    *,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 128,
) -> torch.Tensor:
    """
    Compute activations(bf16) @ weights(int4)^T using Triton.

    Args:
        activations: [tokens, in_features] bf16 tensor.
        packed_weights: [out_features, ceil(in_features / 2)] int8 tensor.
        scales: [out_features] fp16 tensor with row-wise scales.
        block_*: Triton tile sizes.
    """

    if activations.ndim != 2:
        raise ValueError("activations must be 2D [tokens, in_features]")
    if activations.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("activations must be bf16/fp16")
    if packed_weights.dtype != torch.int8:
        raise ValueError("packed_weights must be int8")
    if scales.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("scales must be fp16/bf16")

    _check_cuda(activations)
    _check_cuda(packed_weights)
    _check_cuda(scales)

    tokens, in_features = activations.shape
    out_features, pack_cols = packed_weights.shape
    if pack_cols != (in_features + 1) // 2:
        raise ValueError("packed weight shape incompatible with activations")

    activations = activations.contiguous()
    packed_weights = packed_weights.contiguous()
    scales = scales.contiguous()

    output = torch.empty(
        (tokens, out_features),
        dtype=torch.float32,
        device=activations.device,
    )

    grid = (
        triton.cdiv(tokens, block_m),
        triton.cdiv(out_features, block_n),
    )

    _bf16_int4_kernel[grid](
        activations,
        packed_weights,
        scales,
        output,
        activations.stride(0),
        activations.stride(1),
        packed_weights.stride(0),
        packed_weights.stride(1),
        scales.stride(0),
        output.stride(0),
        output.stride(1),
        tokens,
        out_features,
        in_features,
        pack_cols,
        NUM_TILES_K=triton.cdiv(in_features, block_k),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2,
    )

    return output


__all__ = ["bf16_int4_gemm"]

