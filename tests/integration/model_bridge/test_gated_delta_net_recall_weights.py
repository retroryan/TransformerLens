"""Exact recall weights on tiny gated delta rule models.

The weights times the values must reproduce each linear-attention layer's
output, checked against a float64 recurrence on the same cached hooks for
OLMo Hybrid, Qwen3-Next and Qwen3.5. On OLMo Hybrid, the final state unrolled
from the returned keys must also match the recurrent state in the HF model's
own cache. The 80-token prompt crosses the chunked kernel's 64-position chunk.
"""

import copy
from typing import Callable

import pytest
import torch

from tests.integration.model_bridge.test_olmo_hybrid_separate_projection_gdn import (
    LINEAR_LAYERS,
    _bridge,
    _layer_states,
    _tiny_hf_model,
)
from transformer_lens.factories.architecture_adapter_factory import (
    ArchitectureAdapterFactory,
)
from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
)

try:
    from transformers import Qwen3NextConfig, Qwen3NextForCausalLM

    _QWEN3NEXT_AVAILABLE = True
except ImportError:
    _QWEN3NEXT_AVAILABLE = False

try:
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    _QWEN3_5_AVAILABLE = True
except ImportError:
    _QWEN3_5_AVAILABLE = False

# Both sides are float64 on the same hooks, so only summation order differs.
RECALL_VS_FLOAT64 = 1e-12
# The HF cache state is fp32; same bound the Olmicro 275M checkpoint meets.
UNROLLED_VS_HF_STATE = 2e-6

# Two linear key heads shared by four value heads; with a full-attention
# interval of 2, layers 0 and 2 are the linear ones, as in the OLMo Hybrid model.
_QWEN_SIZES = dict(
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    intermediate_size=128,
    vocab_size=97,
    full_attention_interval=2,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
)


class _Tokenizer:
    pass


def _boot(hf_model: torch.nn.Module, architecture: str) -> TransformerBridge:
    cfg = build_bridge_config_from_hf(hf_model.config, architecture, "tiny", torch.float32)
    adapter = ArchitectureAdapterFactory.select_architecture_adapter(cfg)
    return TransformerBridge(model=hf_model, adapter=adapter, tokenizer=_Tokenizer())


def _qwen3_next_bridge() -> TransformerBridge:
    torch.manual_seed(0)
    cfg = Qwen3NextConfig(
        **_QWEN_SIZES,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    return _boot(Qwen3NextForCausalLM(cfg).eval(), "Qwen3NextForCausalLM")


def _qwen3_5_bridge() -> TransformerBridge:
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(**_QWEN_SIZES)
    return _boot(Qwen3_5ForCausalLM(cfg).eval(), "Qwen3_5ForCausalLM")


_BRIDGES: dict[str, Callable[[], TransformerBridge]] = {
    "olmo_hybrid_neg_eigval": lambda: _bridge(_tiny_hf_model(True)),
    "olmo_hybrid_pos_eigval": lambda: _bridge(_tiny_hf_model(False)),
    "qwen3_next": _qwen3_next_bridge,
    "qwen3_5": _qwen3_5_bridge,
}


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).abs().max() / expected.abs().max()).item()


def _float64_recurrence(cache, prefix: str) -> torch.Tensor:
    """Layer output ``[batch, seq, n_v_heads, v_dim]`` from a forward float64 scan.

    Same steps as HF's ``torch_recurrent_gated_delta_rule`` (decay, read the
    stored value, write the beta-scaled correction, read with the query), without
    its cast to float32.
    """
    query, key, value = (cache[f"{prefix}.hook_{name}"].double() for name in "qkv")
    beta = cache[f"{prefix}.hook_beta"].double()
    g = cache[f"{prefix}.hook_log_decay"].double()
    repeat = value.shape[2] // query.shape[2]
    query = query.repeat_interleave(repeat, dim=2)
    key = key.repeat_interleave(repeat, dim=2)
    query = query * torch.rsqrt((query * query).sum(-1, keepdim=True) + 1e-6)
    query = query * query.shape[-1] ** -0.5
    key = key * torch.rsqrt((key * key).sum(-1, keepdim=True) + 1e-6)

    batch, seq_len, n_heads, k_dim = key.shape
    state = torch.zeros(batch, n_heads, k_dim, value.shape[-1], dtype=torch.float64)
    out = torch.zeros_like(value)
    for t in range(seq_len):
        state = state * g[:, t].exp()[..., None, None]
        stored = (state * key[:, t, ..., None]).sum(-2)
        delta = (value[:, t] - stored) * beta[:, t, :, None]
        state = state + key[:, t, ..., None] * delta[..., None, :]
        out[:, t] = (state * query[:, t, ..., None]).sum(-2)
    return out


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


@pytest.fixture(
    scope="module",
    params=[
        "olmo_hybrid_neg_eigval",
        "olmo_hybrid_pos_eigval",
        pytest.param(
            "qwen3_next",
            marks=pytest.mark.skipif(not _QWEN3NEXT_AVAILABLE, reason="Qwen3Next not available"),
        ),
        pytest.param(
            "qwen3_5",
            marks=pytest.mark.skipif(not _QWEN3_5_AVAILABLE, reason="Qwen3_5 not available"),
        ),
    ],
)
def any_bridge(request) -> TransformerBridge:
    return _BRIDGES[request.param]()


@pytest.fixture(scope="module", params=[9, 80], ids=["seq9", "seq80"])
def recall_run(any_bridge, request):
    torch.manual_seed(1)
    tokens = torch.randint(2, 97, (2, request.param))
    with torch.no_grad():
        _, cache = any_bridge.run_with_cache(tokens)
    return any_bridge, cache


@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_recall_weights_reproduce_layer_output(recall_run, layer_idx):
    bridge, cache = recall_run
    prefix = f"blocks.{layer_idx}.linear_attn"

    recall = bridge.blocks[layer_idx].linear_attn.compute_recall_weights(cache, layer_idx)

    unrolled = torch.einsum("bhts,bshd->bthd", recall.weights, cache[f"{prefix}.hook_v"].double())
    expected = _float64_recurrence(cache, prefix)
    assert _relative_error(unrolled, expected) < RECALL_VS_FLOAT64


@pytest.fixture(scope="module", params=[True, False], ids=["neg_eigval", "pos_eigval"])
def olmo_models(request):
    hf = _tiny_hf_model(request.param)
    # The bridge rebinds the HF modules it wraps; keep an untouched reference.
    reference = copy.deepcopy(hf)
    return _bridge(hf), reference


@pytest.fixture(scope="module", params=[9, 80], ids=["seq9", "seq80"])
def olmo_run(olmo_models, request):
    bridge, reference = olmo_models
    torch.manual_seed(1)
    tokens = torch.randint(2, 97, (2, request.param))
    with torch.no_grad():
        _, cache = bridge.run_with_cache(tokens)
        hf_cache = reference(tokens, use_cache=True).past_key_values
    return bridge, cache, hf_cache


@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_unrolled_final_state_matches_hf_cache(olmo_run, layer_idx):
    bridge, cache, hf_cache = olmo_run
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
