# Copyright (c) OpenMMLab. All rights reserved.
"""Helpers that moved or were removed between Transformers 4 and 5."""
from typing import List, Set, Tuple

import torch
from transformers.generation import GenerationConfig, GenerationMixin
from transformers.pytorch_utils import (apply_chunking_to_forward,
                                        prune_linear_layer)

__all__ = [
    'GenerationConfig', 'GenerationMixin', 'apply_chunking_to_forward',
    'find_pruneable_heads_and_indices', 'prune_linear_layer'
]


def find_pruneable_heads_and_indices(
        heads: List[int], n_heads: int, head_size: int,
        already_pruned_heads: Set[int]) -> Tuple[Set[int], torch.LongTensor]:
    """Find the heads to prune and the indices of the weights to keep.

    Transformers 5 removed this function; this is the Transformers 4
    implementation.

    Args:
        heads (List[int]): The indices of the heads to prune.
        n_heads (int): The number of heads in the model.
        head_size (int): The size of each head.
        already_pruned_heads (Set[int]): The heads already pruned.

    Returns:
        Tuple[Set[int], torch.LongTensor]: The heads to prune, not counting
        those already pruned, and the indices of the rows and columns to
        keep in the layer weights.
    """
    mask = torch.ones(n_heads, head_size)
    heads = set(heads) - already_pruned_heads
    for head in heads:
        # Compute how many pruned heads are before the head and move the
        # index accordingly.
        head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
        mask[head] = 0
    mask = mask.view(-1).contiguous().eq(1)
    index: torch.LongTensor = torch.arange(len(mask))[mask].long()
    return heads, index
