# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations
from typing import Any

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend, 
    AttentionMetadata, 
    AttentionImpl,
)

import torch
import math
from vllm.logger import init_logger
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl

from vllm_omni.diffusion.attention.backends.utils.fastvideo_vsa import (
    is_fastvideo_vsa_available,
    run_fastvideo_vsa,
)

logger = init_logger(__name__)

class FastVideoVSABackend(AttentionBackend):
    """FastVideo VSA backend for non-causal video self-attention."""
    accept_output_buffer: bool = False

    @classmethod
    def supports_attention_mask(cls) -> bool:
        return False
    
    @staticmethod
    def get_name() -> str:
        return "FASTVIDEO_VSA"
    
    @staticmethod
    def get_impl_cls() -> type["FastVideoVSAImpl"]:
        return FastVideoVSAImpl
    
    @staticmethod
    def get_metadata_cls() -> type["AttentionMetadata"]:
        return AttentionMetadata
    
    @staticmethod
    def get_builder_cls():
        return None
    
    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128]

class FastVideoVSAImpl(AttentionImpl):
    """FastVideo VSA implementation with SDPA fallback."""
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: dict[str, Any] | None = None,
        **extra_impl_args: Any,
    ) -> None:
        del extra_impl_args
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_size = head_size
        self.softmax_scale = softmax_scale
        self.causal = causal
        self.prefix = prefix
        self.qkv_layout = (qkv_layout or "BSHD").upper()

        config = dict(backend_kwargs or {})

        self.vsa_sparsity = float(config.get("vsa_sparsity", 0.8))
        self.tile_size = tuple(
            int(value)
            for value in config.get("tile_size", (4, 4, 4))
        )
        self.strict = bool(config.pop("strict", False))

        if config:
            logger.warning("FastVideoVSAImpl ignoring unknown backend options: %s", sorted(config))

        if not 0.0 <= self.vsa_sparsity < 1.0:
            raise ValueError(
                "vsa_sparsity mush satisfy "
                f"0 <= value < 1, got {self.vsa_sparsity}."
            )
        
        if len(self.tile_size) != 3 or any(value <= 0 for value in self.tile_size):
            raise ValueError(
                "tile_size must contain exactly three positive values, "
                f"got {self.tile_size}."
            )
        
        block_elements = math.prod(self.tile_size)
        if block_elements not in (64, 256):
            raise ValueError(
                "FastVideo VSA supports tile volumes 64 and 256, but "
                f"tile_size={self.tile_size} has volume {block_elements}"
            )
        
        self.sdpa_fallback = SDPAImpl(num_heads, head_size, softmax_scale, causal, num_kv_heads, prefix)
    
    def _get_unsupported_reason(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_metadata: AttentionMetadata | None,
    ) -> str | None:
        if not is_fastvideo_vsa_available():
            return "FastVideo Kernel VSA APIs are unavailable"
        
        if query.device.type != "cuda":
            return "FastVideo VSA requires CUDA tensors"
        
        if query.dtype != torch.bfloat16:
            return f"FastVideo VSA supports BF16, got {query.dtype}"

        if not query.dtype == key.dtype == value.dtype:
            return "Q/K/V must use the same dtype"
        
        if not query.device == key.device == value.device:
            return "Q/K/V must use the same device"
        
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
            return "FastVideo VSA expects rank-4 BSHD tensors"
        
        if not query.shape == key.shape == value.shape:
            return "The initial VSA integration supports self-attention only"
        
        if self.causal:
            return "causal attention is unsupported"
        
        if self.num_heads != self.num_kv_heads:
            return "GQA/MQA is unsupported"
        
        if query.shape[2] != self.num_heads:
            return f"Expected {self.num_heads} local query heads, got {query.shape[2]}"
        
        if query.shape[3] != self.head_size:
            return f"Expected head size {self.head_size}, got {query.shape[3]}"
        
        expected_scale = self.head_size**(-0.5)
        if not math.isclose(
            self.softmax_scale,
            expected_scale,
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            return "FastVideo VSA currently assumes softmax_scale=head_size**(-0.5)"
        
        if attn_metadata is None:
            return "Attention metadata is missing"
        
        if attn_metadata.attn_mask is not None:
            return "Attention masks are unsupported"
        
        if (
            attn_metadata.joint_query is not None
            or attn_metadata.joint_key is not None
            or attn_metadata.joint_value is not None
        ):
            return "Joint attention is unsupported"
        
        if attn_metadata.full_attn_spans is not None:
            return "Piecewise attention is unsupported"
        
        raw_shape = attn_metadata.extra.get("dit_seq_shape")
        if raw_shape is None:
            return "attn_metadata.extra['dit_seq_shape'] is missing"
        
        if not isinstance(raw_shape, (tuple, list)) or len(raw_shape) != 3:
            return "dit_seq_shape must contain three integers"
        
        try:
            dit_seq_shape = tuple(int(value) for value in raw_shape)
        except (TypeError, ValueError):
            return "dit_seq_shape must contain three integers"
        
        if any(value <= 0 for value in dit_seq_shape):
            return "dit_seq_shape values must be positive"

        expected_sequence_length = math.prod(dit_seq_shape)

        if query.shape[1] != expected_sequence_length:
            return (
                f"Q sequence length {query.shape[1]} does not "
                f"match dit_seq_shape={dit_seq_shape}"
            )
        
        gate_compress = attn_metadata.extra.get("gate_compress")

        if gate_compress is None:
            return "attn_metadata.extra['gate_compress'] is missing; a VSA-finetuned checkpoint is required"
        
        if not isinstance(gate_compress, torch.Tensor):
            return "gate_compress must be a torch.Tensor"
        
        if gate_compress.shape != query.shape:
            return (
                "gate_compress must have the same BSHD shape as Q; "
                f"got gate={tuple(gate_compress.shape)}, "
                f"Q={tuple(query.shape)}"
            )
        
        if gate_compress.dtype != query.dtype:
            return "gate_compress must use the same dtype as Q"
        
        if gate_compress.device != query.device:
            return "gate_compress must use the same device as Q"
        
        return None
    
    def _fallback_or_raise(
        self,
        reason: str,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> torch.Tensor:
        message = (
            f"FastVideo VSA cannot run for "
            f"{self.prefix or '<unknown layer>'}: {reason}"
        )

        if self.strict:
            raise RuntimeError(message)
        
        logger.warning_once("%s. Falling back to TORCH_SDPA.", message)

        return self.sdpa_fallback.forward_cuda(query, key, value, attn_metadata)
    
    def forward_cuda(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        reason = self._get_unsupported_reason(query, key, value, attn_metadata)

        if reason is not None:
            return self._fallback_or_raise(reason, query, key, value, attn_metadata)
        
        assert attn_metadata is not None

        dit_seq_shape=tuple(
                int(value)
                for value in attn_metadata.extra["dit_seq_shape"]
            ),
        
        gate_compress = attn_metadata.extra["gate_compress"]

        try:
            return run_fastvideo_vsa(query, key, value, gate_compress, dit_seq_shape, self.tile_size, self.vsa_sparsity)
        except (RuntimeError, ValueError, NotImplementedError) as exc:
            return self._fallback_or_raise(
                "FastVideo kernel execution "
                f"failed: {exc}",
                query,
                key,
                value,
                attn_metadata,
            )

    


        