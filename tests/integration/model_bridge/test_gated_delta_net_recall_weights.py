"""Exact recall weights on a tiny OLMo Hybrid, against the kernel and HF's cache.

The weights times the values must reproduce each linear-attention layer's
recurrence output, and the final state unrolled from the returned keys must
match the recurrent state in the HF model's own cache. The 80-token prompt
crosses the chunked kernel's 64-position chunk.
"""

import copy

import pytest
import torch

from tests.integration.model_bridge.test_olmo_hybrid_separate_projection_gdn import (
    LINEAR_LAYERS,
    _bridge,
    _layer_states,
    _tiny_hf_model,
)

# The bounds the Olmicro 275M checkpoint meets in fp32.
RECALL_VS_OUTPUT = 1e-6
UNROLLED_VS_HF_STATE = 2e-6


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).abs().max() / expected.abs().max()).item()


def _unrolled_final_state(
    key: torch.Tensor, value: torch.Tensor, beta: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """Final state ``[head, k_dim, v_dim]`` as a sum of decayed, erased writes.

    One prompt: key ``[seq, head, k_dim]``, value ``[seq, head, v_dim]``,
    beta and g ``[seq, head]``.
    """
    n_heads, k_dim = key.shape[1:]
    identity = torch.eye(k_dim, dtype=key.dtype).expand(n_heads, k_dim, k_dim)
    state = torch.zeros(n_heads, k_dim, value.shape[-1], dtype=key.dtype)
    later = identity
    for source in range(key.shape[0] - 1, -1, -1):
        b = beta[source][:, None, None]
        k = key[source]
        state = state + later @ (b * k[:, :, None] * value[source][:, None, :])
        later = later @ (
            g[source].exp()[:, None, None] * (identity - b * k[:, :, None] * k[:, None, :])
        )
    return state


@pytest.fixture(scope="module", params=[True, False], ids=["neg_eigval", "pos_eigval"])
def models(request):
    hf = _tiny_hf_model(request.param)
    # The bridge rebinds the HF modules it wraps; keep an untouched reference.
    reference = copy.deepcopy(hf)
    return _bridge(hf), reference


@pytest.fixture(scope="module", params=[9, 80], ids=["seq9", "seq80"])
def runs(models, request):
    bridge, reference = models
    torch.manual_seed(1)
    tokens = torch.randint(2, 97, (2, request.param))
    with torch.no_grad():
        _, cache = bridge.run_with_cache(tokens)
        hf_cache = reference(tokens, use_cache=True).past_key_values
    return bridge, cache, hf_cache


@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_recall_weights_reproduce_recurrence_output(runs, layer_idx):
    bridge, cache, _ = runs
    prefix = f"blocks.{layer_idx}.linear_attn"

    recall = bridge.blocks[layer_idx].linear_attn.compute_recall_weights(cache, layer_idx)

    unrolled = torch.einsum("bhts,bshd->bthd", recall.weights, cache[f"{prefix}.hook_v"].double())
    expected = cache[f"{prefix}.hook_recurrence_out"].double()
    assert _relative_error(unrolled, expected) < RECALL_VS_OUTPUT


@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_unrolled_final_state_matches_hf_cache(runs, layer_idx):
    bridge, cache, hf_cache = runs
    prefix = f"blocks.{layer_idx}.linear_attn"

    recall = bridge.blocks[layer_idx].linear_attn.compute_recall_weights(cache, layer_idx)

    value = cache[f"{prefix}.hook_v"].double()
    beta = cache[f"{prefix}.hook_beta"].double()
    g = cache[f"{prefix}.hook_log_decay"].double()
    # The recurrent state is the last state the layer keeps, after the conv states.
    hf_state = _layer_states(hf_cache, layer_idx)[-1].double()
    for prompt in range(hf_state.shape[0]):
        unrolled = _unrolled_final_state(recall.key[prompt], value[prompt], beta[prompt], g[prompt])
        assert _relative_error(unrolled, hf_state[prompt]) < UNROLLED_VS_HF_STATE
