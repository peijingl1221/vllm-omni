# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import vllm_omni.diffusion.models.wan2_2.wan2_2_transformer as wan_module
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
    WanTransformer3DModel,
    WanTransformerBlock,
)


class _AdaIdentity(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
    ) -> torch.Tensor:
        del scale, shift
        return hidden_states


class _CrossNormIdentity(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states


class _SelfAttentionRecorder(nn.Module):
    def __init__(self, num_heads: int = 2, head_dim: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.last_metadata: AttentionMetadata | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb,
        attn_metadata: AttentionMetadata | None,
    ) -> torch.Tensor:
        del rotary_emb
        self.last_metadata = attn_metadata
        return torch.zeros_like(hidden_states)


class _CrossAttentionZero(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attn_metadata,
    ) -> torch.Tensor:
        del encoder_hidden_states, attn_metadata
        return torch.zeros_like(hidden_states)


class _FeedForwardZero(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(hidden_states)


class _GateProjection(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + 1


class _FakeBackend:
    def __init__(self, name: str) -> None:
        self._name = name

    def get_name(self) -> str:
        return self._name


class _FakeWanSelfAttention(nn.Module):
    backend_name = "TORCH_SDPA"

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        **kwargs,
    ) -> None:
        super().__init__()
        del dim, kwargs

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.attn = SimpleNamespace(
            attn_backend=_FakeBackend(self.backend_name)
        )


class _FakeLinear(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        **kwargs,
    ) -> None:
        super().__init__()
        del kwargs

        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.bias = nn.Parameter(torch.empty(output_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states


def _make_forward_only_block(*, with_gate: bool) -> WanTransformerBlock:
    block = WanTransformerBlock.__new__(WanTransformerBlock)
    nn.Module.__init__(block)

    dim = 8
    block.scale_shift_table = nn.Parameter(torch.zeros(1, 6, dim))
    block.norm1 = _AdaIdentity()
    block.norm2 = _CrossNormIdentity()
    block.norm3 = _AdaIdentity()
    block.attn1 = _SelfAttentionRecorder(num_heads=2, head_dim=4)
    block.attn2 = _CrossAttentionZero()
    block.ffn = _FeedForwardZero()
    block.to_gate_compress = _GateProjection() if with_gate else None
    block.use_fastvideo_vsa = with_gate

    return block


def test_block_adds_vsa_shape_and_gate_to_attention_metadata() -> None:
    block = _make_forward_only_block(with_gate=True)

    hidden_states = torch.randn(1, 8, 8)
    encoder_hidden_states = torch.randn(1, 4, 8)
    temb = torch.zeros(1, 6, 8)

    output = block(
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb=(torch.empty(0), torch.empty(0)),
        hidden_states_mask=None,
        dit_seq_shape=(1, 2, 4),
    )

    assert output.shape == hidden_states.shape

    metadata = block.attn1.last_metadata
    assert metadata is not None
    assert metadata.extra["dit_seq_shape"] == (1, 2, 4)

    gate = metadata.extra["gate_compress"]
    assert gate.shape == (1, 8, 2, 4)

    torch.testing.assert_close(
        gate.flatten(2),
        hidden_states + 1,
    )


def test_non_vsa_block_does_not_add_gate() -> None:
    block = _make_forward_only_block(with_gate=False)

    hidden_states = torch.randn(1, 8, 8)
    encoder_hidden_states = torch.randn(1, 4, 8)
    temb = torch.zeros(1, 6, 8)

    block(
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb=(torch.empty(0), torch.empty(0)),
        hidden_states_mask=None,
        dit_seq_shape=(1, 2, 4),
    )

    metadata = block.attn1.last_metadata
    assert metadata is not None
    assert metadata.extra["dit_seq_shape"] == (1, 2, 4)
    assert "gate_compress" not in metadata.extra


def test_block_constructor_creates_gate_only_for_fastvideo_vsa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wan_module, "WanSelfAttention", _FakeWanSelfAttention)
    monkeypatch.setattr(
        wan_module,
        "WanCrossAttention",
        lambda **kwargs: nn.Identity(),
    )
    monkeypatch.setattr(
        wan_module,
        "WanFeedForward",
        lambda **kwargs: nn.Identity(),
    )
    monkeypatch.setattr(
        wan_module,
        "AdaLayerNorm",
        lambda *args, **kwargs: nn.Identity(),
    )
    monkeypatch.setattr(
        wan_module,
        "LayerNorm",
        lambda *args, **kwargs: nn.Identity(),
    )
    monkeypatch.setattr(wan_module, "ColumnParallelLinear", _FakeLinear)
    monkeypatch.setattr(
        wan_module,
        "get_current_diffusion_config_or_none",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(sequence_parallel_size=1)
        ),
    )

    _FakeWanSelfAttention.backend_name = "FASTVIDEO_VSA"

    vsa_block = WanTransformerBlock(
        dim=8,
        ffn_dim=16,
        num_heads=2,
        prefix="blocks.0",
    )

    assert vsa_block.use_fastvideo_vsa
    assert vsa_block.to_gate_compress is not None

    _FakeWanSelfAttention.backend_name = "TORCH_SDPA"

    sdpa_block = WanTransformerBlock(
        dim=8,
        ffn_dim=16,
        num_heads=2,
        prefix="blocks.0",
    )

    assert not sdpa_block.use_fastvideo_vsa
    assert sdpa_block.to_gate_compress is None


def test_block_constructor_rejects_sequence_parallel_vsa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wan_module, "WanSelfAttention", _FakeWanSelfAttention)
    monkeypatch.setattr(
        wan_module,
        "WanCrossAttention",
        lambda **kwargs: nn.Identity(),
    )
    monkeypatch.setattr(
        wan_module,
        "WanFeedForward",
        lambda **kwargs: nn.Identity(),
    )
    monkeypatch.setattr(
        wan_module,
        "AdaLayerNorm",
        lambda *args, **kwargs: nn.Identity(),
    )
    monkeypatch.setattr(
        wan_module,
        "LayerNorm",
        lambda *args, **kwargs: nn.Identity(),
    )
    monkeypatch.setattr(wan_module, "ColumnParallelLinear", _FakeLinear)
    monkeypatch.setattr(
        wan_module,
        "get_current_diffusion_config_or_none",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(sequence_parallel_size=2)
        ),
    )

    _FakeWanSelfAttention.backend_name = "FASTVIDEO_VSA"

    with pytest.raises(NotImplementedError, match="sequence parallelism"):
        WanTransformerBlock(
            dim=8,
            ffn_dim=16,
            num_heads=2,
            prefix="blocks.0",
        )


def _make_weight_loading_model(
    *,
    with_gate: bool,
) -> WanTransformer3DModel:
    model = WanTransformer3DModel.__new__(WanTransformer3DModel)
    nn.Module.__init__(model)

    if with_gate:
        block = nn.Module()
        block.to_gate_compress = nn.Linear(4, 4)
        model.blocks = nn.ModuleList([block])
    else:
        model.blocks = nn.ModuleList([nn.Identity()])

    return model


def test_vsa_checkpoint_must_contain_gate_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _make_weight_loading_model(with_gate=True)

    monkeypatch.setattr(wan_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        wan_module,
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        wan_module,
        "is_pp_missing_parameter",
        lambda *args: False,
    )

    with pytest.raises(ValueError, match="to_gate_compress"):
        WanTransformer3DModel.load_weights(model, [])


def test_vsa_gate_weights_are_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _make_weight_loading_model(with_gate=True)

    monkeypatch.setattr(wan_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        wan_module,
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        wan_module,
        "is_pp_missing_parameter",
        lambda *args: False,
    )

    gate_module = model.blocks[0].to_gate_compress
    weight = torch.randn_like(gate_module.weight)
    bias = torch.randn_like(gate_module.bias)

    loaded = WanTransformer3DModel.load_weights(
        model,
        [
            ("blocks.0.to_gate_compress.weight", weight),
            ("blocks.0.to_gate_compress.bias", bias),
        ],
    )

    torch.testing.assert_close(gate_module.weight, weight)
    torch.testing.assert_close(gate_module.bias, bias)

    assert "blocks.0.to_gate_compress.weight" in loaded
    assert "blocks.0.to_gate_compress.bias" in loaded


def test_non_vsa_model_does_not_require_gate_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _make_weight_loading_model(with_gate=False)

    monkeypatch.setattr(wan_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        wan_module,
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        wan_module,
        "is_pp_missing_parameter",
        lambda *args: False,
    )

    assert WanTransformer3DModel.load_weights(model, []) == set()