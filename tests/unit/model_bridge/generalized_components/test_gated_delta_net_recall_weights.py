"""GatedDeltaNetBridge.compute_recall_weights on synthetic cached hooks.

The read-out unrolls the gated delta rule into one weight per head, target and
source. These tests pin it against the bridge's own eager scan, with grouped
query heads and write strengths up to 2, and check the erase term by hand.
"""

from typing import Any

import pytest
import torch

from transformer_lens.ActivationCache import ActivationCache
from transformer_lens.model_bridge.generalized_components.gated_delta_net import (
    GatedDeltaNetBridge,
)

PREFIX = "blocks.0.linear_attn"


def _hook_tensors(
    batch: int, seq: int, n_k: int, n_v: int, k_dim: int, v_dim: int, max_beta: float
) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        f"{PREFIX}.hook_q": torch.randn(batch, seq, n_k, k_dim, dtype=torch.float64),
        f"{PREFIX}.hook_k": torch.randn(batch, seq, n_k, k_dim, dtype=torch.float64),
        f"{PREFIX}.hook_v": torch.randn(batch, seq, n_v, v_dim, dtype=torch.float64),
        f"{PREFIX}.hook_beta": max_beta * torch.rand(batch, seq, n_v, dtype=torch.float64),
        f"{PREFIX}.hook_log_decay": -torch.rand(batch, seq, n_v, dtype=torch.float64),
    }


def _hooks(**shape: Any) -> ActivationCache:
    # The read-out only indexes the cache, so no model is needed behind it.
    return ActivationCache(_hook_tensors(**shape), model=None)


@pytest.mark.parametrize("max_beta", [1.0, 2.0], ids=["sigmoid", "neg_eigval"])
def test_weights_times_values_match_eager_scan(max_beta: float) -> None:
    bridge = GatedDeltaNetBridge(name="linear_attn")
    cache = _hooks(batch=2, seq=11, n_k=2, n_v=4, k_dim=8, v_dim=6, max_beta=max_beta)

    recall = bridge.compute_recall_weights(cache, layer_idx=0)

    query = cache[f"{PREFIX}.hook_q"].repeat_interleave(2, dim=2)
    key = cache[f"{PREFIX}.hook_k"].repeat_interleave(2, dim=2)
    value = cache[f"{PREFIX}.hook_v"]
    _, scan_out = bridge._gated_delta_scan(
        query,
        key,
        value,
        cache[f"{PREFIX}.hook_log_decay"],
        cache[f"{PREFIX}.hook_beta"],
        fire_hook=False,
    )
    unrolled = torch.einsum("bhts,bshd->bthd", recall.weights, value)
    torch.testing.assert_close(unrolled, scan_out.double(), rtol=0.0, atol=1e-6)


def test_returns_the_normalized_scaled_query_and_key() -> None:
    bridge = GatedDeltaNetBridge(name="linear_attn")
    cache = _hooks(batch=1, seq=5, n_k=2, n_v=4, k_dim=8, v_dim=6, max_beta=1.0)

    recall = bridge.compute_recall_weights(cache, layer_idx=0)

    query = cache[f"{PREFIX}.hook_q"].repeat_interleave(2, dim=2)
    key = cache[f"{PREFIX}.hook_k"].repeat_interleave(2, dim=2)
    assert recall.query.dtype == recall.key.dtype == recall.weights.dtype == torch.float64
    torch.testing.assert_close(recall.query, bridge._l2norm(query) * 8**-0.5, rtol=0.0, atol=0.0)
    torch.testing.assert_close(recall.key, bridge._l2norm(key), rtol=0.0, atol=0.0)


def test_weights_are_causal() -> None:
    bridge = GatedDeltaNetBridge(name="linear_attn")
    cache = _hooks(batch=1, seq=7, n_k=1, n_v=1, k_dim=4, v_dim=4, max_beta=1.0)

    weights = bridge.compute_recall_weights(cache, layer_idx=0).weights

    above = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=1)
    assert weights.shape == (1, 1, 7, 7)
    assert torch.all(weights[..., above] == 0)
    assert torch.all(weights[..., ~above] != 0)


def test_full_strength_write_erases_earlier_source_on_same_key() -> None:
    """A later write with beta=1 to the same key replaces what the earlier one stored."""
    bridge = GatedDeltaNetBridge(name="linear_attn")
    same_vector = torch.tensor([1.0, 0.0]).expand(1, 2, 1, 2)  # [batch, seq, head, dim]
    cache = ActivationCache(
        {
            f"{PREFIX}.hook_q": same_vector,
            f"{PREFIX}.hook_k": same_vector,
            f"{PREFIX}.hook_beta": torch.tensor([[[0.5], [1.0]]]),
            f"{PREFIX}.hook_log_decay": torch.tensor([[[-0.1], [-0.2]]]),
        },
        model=None,
    )

    recall = bridge.compute_recall_weights(cache, layer_idx=0)

    q = recall.query[0, 1, 0, 0].item()
    k = recall.key[0, 0, 0, 0].item()  # 1 up to the L2 norm's epsilon
    assert recall.weights[0, 0, 1, 1].item() == pytest.approx(1.0 * k * q, abs=1e-15)
    # Hand unroll: beta_0 * exp(g_1) * (k_0 . (q_1 - beta_1 (k_1 . q_1) k_1)).
    expected = 0.5 * torch.tensor(-0.2, dtype=torch.float64).exp().item() * k * (q - k * q * k)
    assert recall.weights[0, 0, 1, 0].item() == pytest.approx(expected, abs=1e-15)
    # Effective attention would keep beta_0 * exp(g_1) * (k_0 . q_1), about 0.29 here.
    assert abs(recall.weights[0, 0, 1, 0].item()) < 1e-6


def test_missing_hook_raises() -> None:
    bridge = GatedDeltaNetBridge(name="linear_attn")
    tensors = _hook_tensors(batch=1, seq=3, n_k=1, n_v=1, k_dim=4, v_dim=4, max_beta=1.0)
    del tensors[f"{PREFIX}.hook_log_decay"]
    cache = ActivationCache(tensors, model=None)

    with pytest.raises(RuntimeError, match="hook_log_decay"):
        bridge.compute_recall_weights(cache, layer_idx=0)
