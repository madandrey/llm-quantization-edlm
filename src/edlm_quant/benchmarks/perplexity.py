"""
Perplexity evaluation on WikiText-2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional

import torch
from datasets import load_dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase


@dataclass
class PerplexityResult:
    ppl: float
    loss: float
    tokens: int


def _iter_token_chunks(
    tokenizer: PreTrainedTokenizerBase,
    split: str,
    seq_len: int,
    max_docs: Optional[int] = None,
) -> Iterable[torch.LongTensor]:
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    if max_docs is not None:
        dataset = dataset.select(range(max_docs))

    buffer: List[int] = []
    eos_id = tokenizer.eos_token_id or tokenizer.pad_token_id
    for sample in dataset["text"]:
        if sample.strip() == "":
            continue
        tokens = tokenizer.encode(sample, add_special_tokens=False)
        buffer.extend(tokens + ([eos_id] if eos_id is not None else []))
        while len(buffer) >= seq_len + 1:
            chunk = buffer[: seq_len + 1]
            buffer = buffer[seq_len:]
            yield torch.tensor(chunk, dtype=torch.long)


def evaluate_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    seq_len: int = 512,
    max_docs: Optional[int] = None,
) -> PerplexityResult:
    """
    Compute perplexity on WikiText-2 test split.
    """

    device = next(model.parameters()).device
    total_loss = 0.0
    total_batches = 0
    total_tokens = 0

    model.eval()
    with torch.no_grad():
        for chunk in _iter_token_chunks(
            tokenizer, split="test", seq_len=seq_len, max_docs=max_docs
        ):
            chunk = chunk.to(device)
            inputs = chunk[:-1].unsqueeze(0)
            labels = chunk[1:].unsqueeze(0)
            outputs = model(input_ids=inputs, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            total_batches += 1
            total_tokens += labels.numel()

    mean_loss = total_loss / max(total_batches, 1)
    ppl = math.exp(mean_loss)
    return PerplexityResult(ppl=ppl, loss=mean_loss, tokens=total_tokens)


__all__ = ["evaluate_perplexity", "PerplexityResult"]

