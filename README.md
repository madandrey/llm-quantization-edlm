# EDLM INT4 Quantization

Custom Triton kernels for 4-bit weight quantization + inference of Llama-3.2-1B-Instruct.

## Features

- Row-wise symmetric fp16 → int4 quantization kernel with 4× memory reduction
- Triton GEMM kernel for bf16 activations @ int4 weights (`X16 @ W4^T`)
- Drop-in `QuantizedLinear` PyTorch module that replaces HF linear layers
- Matmul throughput benchmark comparing bf16 vs int4 for Llama-sized layers
- WikiText-2 perplexity evaluation for both bf16 and quantized variants

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Ensure you have a CUDA-capable GPU + the matching PyTorch build.

## Quantize the model

```bash
python scripts/quantize_llama.py \
  --model unsloth/Llama-3.2-1B-Instruct \
  --output llama-3.2-1b-int4.pt
```

This loads the bf16 checkpoint, replaces every linear layer with its INT4 counterpart, and saves the packed state dict.

## Benchmark matmul speed

```bash
python scripts/benchmark_matmul.py --seq-lengths 128 512 2048
```

The script prints latency and throughput for `bf16@bf16` vs `bf16@int4` across attention & MLP shapes used in Llama-3.2-1B.

## Evaluate WikiText-2 perplexity

```bash
python scripts/eval_wikitext.py --seq-len 512            # bf16 baseline
python scripts/eval_wikitext.py --seq-len 512 --quantize # INT4 variant
```

Both runs share the same evaluation loop for apples-to-apples comparisons.