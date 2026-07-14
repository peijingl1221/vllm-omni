# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.fastvideo_vsa import (
    FastVideoVSABackend,
    FastVideoVSAImpl,
)
from vllm_omni.diffusion.attention.backends.registry import (
    DiffusionAttentionBackendEnum,
)
from vllm_omni.diffusion.attention.backends.utils import fastvideo_vsa as vsa_utils


def _make_impl(
    *,
    strict: bool = False,
    tile_size: tuple[int, int, int] = (4, 4, 4),
    vsa_sparsity: float = 0.8,
) -> FastVideoVSAImpl:
    return FastVideoVSAImpl(
        num_heads=2,
        head_size=64,
        softmax_scale=64**-0.5,
        causal=False,
        num_kv_heads=2,
        prefix="blocks.0.attn1",
        backend_kwargs={
            "strict": strict,
            "tile_size": tile_size,
            "vsa_sparsity": vsa_sparsity,
        },
    )


def test_backend_is_registered() -> None:
    backend = DiffusionAttentionBackendEnum.FASTVIDEO_VSA
    assert backend.get_path().endswith("fastvideo_vsa.FastVideoVSABackend")


def test_backend_interface() -> None:
    assert FastVideoVSABackend.get_name() == "FASTVIDEO_VSA"
    assert FastVideoVSABackend.get_impl_cls() is FastVideoVSAImpl
    assert FastVideoVSABackend.get_metadata_cls() is AttentionMetadata
    assert FastVideoVSABackend.get_builder_cls() is None
    assert FastVideoVSABackend.get_supported_head_sizes() == [64, 128]
    assert not FastVideoVSABackend.supports_attention_mask()


@pytest.mark.parametrize("value", [-0.1, 1.0, 1.5])
def test_rejects_invalid_sparsity(value: float) -> None:
    with pytest.raises(ValueError, match="vsa_sparsity"):
        _make_impl(vsa_sparsity=value)


@pytest.mark.parametrize(
    "tile_size",
    [
        (4, 4),
        (4, 4, 0),
        (2, 2, 2),
        (4, 4, 8),
    ],
)
def test_rejects_invalid_tile_size(tile_size: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="tile_size|tile volumes"):
        _make_impl(tile_size=tile_size)  # type: ignore[arg-type]


def test_tile_and_untile_restore_original_order() -> None:
    original = torch.arange(5, dtype=torch.float32).reshape(1, 5, 1, 1)
    tile_partition_indices = torch.tensor([0, 2, 4, 1, 3])
    reverse_tile_partition_indices = torch.argsort(tile_partition_indices)
    non_pad_index = torch.tensor([0, 1, 4, 5, 6])

    tiled = vsa_utils._tile_and_pad(
        original,
        tile_partition_indices=tile_partition_indices,
        non_pad_index=non_pad_index,
        padded_sequence_length=8,
    )

    restored = vsa_utils._untile_and_unpad(
        tiled,
        non_pad_index=non_pad_index,
        reverse_tile_partition_indices=reverse_tile_partition_indices,
    )

    torch.testing.assert_close(restored, original)


def test_non_strict_mode_falls_back_to_sdpa_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    impl = _make_impl(strict=False)
    query = torch.randn(1, 8, 2, 64)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.backends.fastvideo_vsa."
        "is_fastvideo_vsa_available",
        lambda: True,
    )

    actual = impl.forward_cuda(query, key, value, None)
    expected = impl.sdpa_fallback.forward_cuda(query, key, value, None)

    torch.testing.assert_close(actual, expected)


def test_strict_mode_raises_instead_of_falling_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    impl = _make_impl(strict=True)
    query = torch.randn(1, 8, 2, 64)

    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.backends.fastvideo_vsa."
        "is_fastvideo_vsa_available",
        lambda: True,
    )

    with pytest.raises(RuntimeError, match="requires CUDA tensors"):
        impl.forward_cuda(query, query, query, None)


def test_forward_passes_runtime_metadata_to_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    impl = _make_impl(strict=True)
    query = torch.randn(1, 64, 2, 64, dtype=torch.bfloat16)
    gate = torch.randn_like(query)

    metadata = AttentionMetadata(
        extra={
            "dit_seq_shape": (4, 4, 4),
            "gate_compress": gate,
        }
    )

    kernel = Mock(return_value=torch.zeros_like(query))

    monkeypatch.setattr(impl, "_get_unsupported_reason", lambda *args: None)
    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.backends.fastvideo_vsa."
        "run_fastvideo_vsa",
        kernel,
    )

    output = impl.forward_cuda(query, query, query, metadata)

    torch.testing.assert_close(output, torch.zeros_like(query))
    kernel.assert_called_once_with(
        query,
        query,
        query,
        gate,
        dit_seq_shape=(4, 4, 4),
        tile_size=(4, 4, 4),
        vsa_sparsity=0.8,
    )


def test_kernel_error_falls_back_when_not_strict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    impl = _make_impl(strict=False)
    query = torch.randn(1, 8, 2, 64)

    metadata = AttentionMetadata(
        extra={
            "dit_seq_shape": (1, 2, 4),
            "gate_compress": torch.randn_like(query),
        }
    )

    monkeypatch.setattr(impl, "_get_unsupported_reason", lambda *args: None)
    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.backends.fastvideo_vsa."
        "run_fastvideo_vsa",
        Mock(side_effect=RuntimeError("kernel failed")),
    )

    actual = impl.forward_cuda(query, query, query, metadata)
    expected = impl.sdpa_fallback.forward_cuda(query, query, query, metadata)

    torch.testing.assert_close(actual, expected)


def test_compute_topk_is_bounded() -> None:
    assert vsa_utils._compute_topk(10, 0.0) == 10
    assert vsa_utils._compute_topk(10, 0.8) == 2
    assert vsa_utils._compute_topk(10, 0.99) == 1


def test_dispatch_uses_bhsd_path_for_64_token_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = torch.randn(1, 64, 2, 64)
    gate = torch.randn_like(query)
    variable_block_sizes = torch.tensor([64], dtype=torch.int32)

    kernel = Mock(side_effect=lambda q, k, v, *args, **kwargs: q)

    monkeypatch.setattr(vsa_utils, "video_sparse_attn", kernel)
    monkeypatch.setattr(vsa_utils, "video_sparse_attn_bshd", None)

    output = vsa_utils._dispatch_fastvideo_vsa(
        query,
        query,
        query,
        gate,
        variable_block_sizes=variable_block_sizes,
        topk=1,
        tile_size=(4, 4, 4),
    )

    assert output.shape == query.shape

    called_query = kernel.call_args.args[0]
    called_gate = kernel.call_args.kwargs["compress_attn_weight"]

    assert called_query.shape == (1, 2, 64, 64)
    assert called_gate.shape == (1, 2, 64, 64)


def test_dispatch_uses_bshd_path_for_256_token_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query = torch.randn(1, 256, 2, 64)
    gate = torch.randn_like(query)
    variable_block_sizes = torch.tensor([256], dtype=torch.int32)

    kernel = Mock(side_effect=lambda q, k, v, *args, **kwargs: q)
    monkeypatch.setattr(vsa_utils, "video_sparse_attn_bshd", kernel)

    output = vsa_utils._dispatch_fastvideo_vsa(
        query,
        query,
        query,
        gate,
        variable_block_sizes=variable_block_sizes,
        topk=1,
        tile_size=(4, 8, 8),
    )

    assert output.shape == query.shape

    called_query = kernel.call_args.args[0]
    called_gate = kernel.call_args.kwargs["compress_attn_weight"]

    assert called_query.shape == query.shape
    assert called_gate.shape == gate.shape


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 8,
    reason="FastVideo VSA smoke test requires a BF16-capable CUDA GPU",
)
def test_fastvideo_vsa_cuda_smoke() -> None:
    if not vsa_utils.is_fastvideo_vsa_available():
        pytest.skip("fastvideo_kernel VSA APIs are not installed")

    torch.manual_seed(0)

    device = torch.device("cuda")
    query = torch.randn(
        1,
        64,
        2,
        64,
        device=device,
        dtype=torch.bfloat16,
    )
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    gate = torch.randn_like(query)

    output = vsa_utils.run_fastvideo_vsa(
        query,
        key,
        value,
        gate,
        dit_seq_shape=(4, 4, 4),
        tile_size=(4, 4, 4),
        vsa_sparsity=0.0,
    )

    assert output.shape == query.shape
    assert output.dtype == query.dtype
    assert torch.isfinite(output).all()