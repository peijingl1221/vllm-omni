# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
import torch
from typing import Any

_FASTVIDEO_IMPORT_ERROR: Exception | None = None

try:
    from fastvideo_kernel import (
        build_vsa_metadata,
        video_sparse_attn,
        video_sparse_attn_bshd,
    )
    _FASTVIDEO_VSA_AVAILABLE = True
except Exception as exc:
    build_vsa_metadata = None
    video_sparse_attn = None
    video_sparse_attn_bshd = None
    _FASTVIDEO_VSA_AVAILABLE = False
    _FASTVIDEO_IMPORT_ERROR = exc

def is_fastvideo_vsa_available() -> bool:
    return _FASTVIDEO_VSA_AVAILABLE

def get_fastvideo_vsa_import_error() -> Exception | None:
    return _FASTVIDEO_IMPORT_ERROR

def clear_fastvideo_vsa_metadata_cache() -> None:
    _get_cached_vsa_metadata.cache_clear()

@lru_cache(maxsize=32)
def _get_cached_vsa_metadata(
    dit_seq_shape: tuple[int, int, int],
    tile_size: tuple[int, int, int],
    device_type: str,
    device_index: int,
) -> dict[str, Any]:
    """Build and cache shape-dependent VSA metadata."""
    if build_vsa_metadata is None:
        raise RuntimeError("FastVudei VSA metadata builder is unavailable") from _FASTVIDEO_IMPORT_ERROR
    device = torch.device(device_type, device_index)
    return build_vsa_metadata(dit_seq_shape, tile_size, device)

def _tile_and_pad(
    tensor: torch.Tensor,
    *,
    tile_partition_indices: torch.Tensor,
    non_pad_index: torch.Tensor,
    padded_sequence_length: int,
) -> torch.Tensor:
    """Convert raster-order tokens to block-padded tile order."""
    tiled = tensor.index_select(1, tile_partition_indices)
    output = tensor.new_zeros(
        tensor.shape[0],
        padded_sequence_length,
        tensor.shape[2],
        tensor.shape[3]    
    )
    output.index_copy_(1, non_pad_index, tiled)
    return output

def _untile_and_unpad(
    tensor: torch.Tensor,
    *,
    non_pad_index: torch.Tensor,
    reverse_tile_partition_indices: torch.Tensor,
) -> torch.Tensor:
    """Remove padding and restore original raster token order."""
    tile_order = tensor.index_select(1, non_pad_index)
    return tile_order.index_select(1, reverse_tile_partition_indices)

def _compute_topk(num_blocks: int, vsa_sparsity: float) -> int:
    """Convert sparsity to a bounded number of selected KV blocks."""
    topk = math.ceil((1.0 - vsa_sparsity) * num_blocks)
    return max(1, min(topk, num_blocks))

def _dispatch_fastvideo_vsa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate_compress: torch.Tensor,
        *,
        variable_block_sizes: torch.Tensor,
        topk: int,
        tile_size: tuple[int, int, int],
) -> torch.Tensor:
    """Dispatch padded BSHD tensors to the appropriate FastVideo layout."""
    block_elements = math.prod(tile_size)
    if block_elements == 256 and video_sparse_attn_bshd is not None:
        return video_sparse_attn_bshd(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            variable_block_sizes,
            variable_block_sizes,
            topk,
            block_size=tile_size,
            compress_attn_weight=gate_compress.contiguous(),
        )

    if video_sparse_attn is None:
        raise RuntimeError("FastVideo video_sparse_attn is unavailable")
    
    output = video_sparse_attn(
        query.transpose(1, 2).contiguous(),
        key.transpose(1, 2).contiguous(),
        value.transpose(1, 2).contiguous(),
        variable_block_sizes,
        variable_block_sizes,
        topk,
        block_size=tile_size,
        compress_attn_weight=gate_compress.transpose(1, 2).contiguous(),
    )
    return output.transpose(1, 2).contiguous()

def run_fastvideo_vsa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate_compress: torch.Tensor,
        *,
        dit_seq_shape: tuple[int, int, int],
        tile_size: tuple[int, int, int],
        vsa_sparsity: float,
) -> torch.Tensor:
    """Execute FastVideo VSA.
    All input and output tensors use BSHD layout: [batch, sequence, heads, head_dim]
    """
    if not _FASTVIDEO_VSA_AVAILABLE:
        raise RuntimeError("FastVideo VSA in unavailable.")
    
    if query.device.type != "cuda":
        raise ValueError(f"FastVideo VSA requires CUDA tensors, got {query.device}")
    
    device_index = query.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()

    metadata = _get_cached_vsa_metadata(dit_seq_shape, tile_size, query.device.type, device_index)
    tile_partition_indices = metadata["tile_partition_indices"]
    reverse_tile_partition_indices = metadata["reverse_tile_partition_indices"]
    variable_block_sizes = metadata["variable_block_sizes"]
    non_pad_index = metadata["non_pad_index"]
    max_block_size = int(metadata["max_block_size"])
    num_blocks = int(variable_block_sizes.numel())
    padded_sequence_length = num_blocks * max_block_size

    # Tile Q/K/V/gate together to reduce indexing operations
    batch_size = query.shape[0]
    qkvg = torch.cat((query, key, value, gate_compress), dim=0)
    qkvg = _tile_and_pad(qkvg, tile_partition_indices, non_pad_index, padded_sequence_length)
    query, key, value, gate_compress = qkvg.split(batch_size, dim=0)
    topk = _compute_topk(num_blocks, vsa_sparsity)

    output = _dispatch_fastvideo_vsa(query, key, value, gate_compress, variable_block_sizes, topk, tile_size)

    return _untile_and_unpad(output, non_pad_index, reverse_tile_partition_indices)