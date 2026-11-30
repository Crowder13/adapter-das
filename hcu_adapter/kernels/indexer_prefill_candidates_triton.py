# SPDX-License-Identifier: Apache-2.0
"""Select Top512 from the live FP4 candidate blocks on gfx938."""
import torch
import triton
import triton.language as tl

from .indexer_topk_post_triton import _supported_device


@triton.jit
def _sort_blocks(candidates, ordered, width: tl.constexpr, stride: tl.constexpr,
                 blocks: tl.constexpr, block_size: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, blocks)
    block = tl.load(candidates + row * stride + col)
    # The upstream mask maps overflow blocks to a single final score.
    edge = tl.cdiv(width, block_size)
    block = tl.where(block < 0, 2147483647, tl.minimum(block, edge))
    tl.store(ordered + row * blocks + col, tl.sort(block))


@triton.jit
def _pack_candidates(logits, ordered, lengths, scores, row_stride: tl.constexpr,
                     width: tl.constexpr, blocks: tl.constexpr, block_size: tl.constexpr,
                     tile: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    bank = col // block_size
    block = tl.load(ordered + row * blocks + bank)
    previous = tl.load(ordered + row * blocks + bank - 1, bank > 0, other=-1)
    edge = tl.cdiv(width, block_size)
    token = block.to(tl.int64) * block_size + col % block_size
    # The last real block already contains the edge when both are present.
    edge_only = (block == edge) & (previous < edge - 1) & (col % block_size == 0)
    token = tl.where(edge_only, width - 1, token)
    valid = (block != previous) & (token < width) & (token < tl.load(lengths + row))
    score = tl.load(logits + row * row_stride + token, valid, other=-float('inf'))
    tl.store(scores + row * (blocks * block_size) + col, score)


@triton.jit
def _restore_indices(ordered, values, indices, lengths, output, stride: tl.constexpr,
                     width: tl.constexpr, blocks: tl.constexpr, block_size: tl.constexpr,
                     k: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, k)
    idx = tl.load(indices + row * k + lane)
    value = tl.load(values + row * k + lane)
    block = tl.load(ordered + row * blocks + idx // block_size)
    token = tl.minimum(block.to(tl.int64) * block_size + idx % block_size, width - 1).to(tl.int32)
    if tl.load(lengths + row) <= k:
        token = tl.sort(tl.where(value == -float('inf'), 2147483647, token))
        token = tl.where(token == 2147483647, -1, token)
    else:
        token = tl.where(value == -float('inf'), -1, token)
    tl.store(output + row * stride + lane, token)


def select_masked_prefill_topk(logits, lengths, candidates, output, block_size):
    """Return False for layouts outside the checked wide-score prefill path."""
    if logits.ndim != 2:
        return False
    rows, width = logits.shape
    # Short batches can select a different tied-score ordering in torch.topk.
    if (rows < 128 or block_size != 8 or width <= 32768 or logits.dtype != torch.float32
            or not logits.is_cuda or logits.stride(1) != 1
            or candidates.shape != (rows, 2048) or candidates.dtype != torch.int32
            or candidates.stride(1) != 1 or output.shape != (rows, 512)
            or output.stride(1) != 1 or output.dtype != torch.int32
            or lengths.shape != (rows,) or lengths.dtype != torch.int32
            or not lengths.is_contiguous()
            or any(t.device != logits.device for t in (candidates, output, lengths))
            or not _supported_device(logits.device.index)):
        return False
    blocks = candidates.shape[1]
    ordered = torch.empty((rows, blocks), dtype=torch.int32, device=logits.device)
    _sort_blocks[(rows,)](candidates, ordered, width, candidates.stride(0),
                          blocks, block_size, num_warps=8)
    scores = logits.new_empty((rows, blocks * block_size))
    _pack_candidates[(rows, scores.shape[1] // 512)](
        logits, ordered, lengths, scores, logits.stride(0), width, blocks, block_size, 512)
    values, indices = scores.topk(output.shape[1], dim=1)
    _restore_indices[(rows,)](ordered, values, indices, lengths, output, output.stride(0),
                              width, blocks, block_size, output.shape[1])
    return True
