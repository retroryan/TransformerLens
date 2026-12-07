"""OLMo Hybrid linear attention through SeparateProjectionGatedDeltaNetBridge.

Builds a tiny from_config OLMo Hybrid (no checkpoint or tokenizer download) and
pins the hooked forward bit-exact against HF's own linear-attention layers, on
both the split-convolution layout (transformers < 5.15) and the fused one.
"""

import copy
import inspect

import pytest
import torch
from transformers import AutoModelForCausalLM

from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components import (
    SeparateProjectionGatedDeltaNetBridge,
)
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
)
from transformer_lens.model_bridge.supported_architectures.olmo_hybrid import (
    OlmoHybridArchitectureAdapter,
)

LAYER_TYPES = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
LINEAR_LAYERS = [0, 2]
D_MODEL = 64
INNER_HOOKS = [
    "hook_in",
    "hook_q_pre_conv",
    "hook_k_pre_conv",
    "hook_v_pre_conv",
    "hook_q",
    "hook_k",
    "hook_v",
    "hook_beta_logit",
    "hook_beta",
    "hook_log_decay",
    "hook_recurrence_out",
    "hook_gate_input",
    "hook_out",
]


def _tiny_hf_model(allow_neg_eigval: bool) -> torch.nn.Module:
    from transformers.models.olmo_hybrid import OlmoHybridConfig

    torch.manual_seed(0)
    cfg = OlmoHybridConfig(
        vocab_size=97,
        hidden_size=D_MODEL,
        intermediate_size=128,
        num_hidden_layers=len(LAYER_TYPES),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        pad_token_id=0,
        layer_types=LAYER_TYPES,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        linear_allow_neg_eigval=allow_neg_eigval,
    )
    hf = AutoModelForCausalLM.from_config(
        cfg, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    # Norm weights start at one; perturb them so the gated output norm is not an identity.
    with torch.no_grad():
        for name, param in hf.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.add_(0.3 * torch.randn_like(param))
    return hf


def _bridge(hf: torch.nn.Module) -> TransformerBridge:
    bridge_cfg = build_bridge_config_from_hf(
        hf.config, "OlmoHybridForCausalLM", "olmo-hybrid-tiny", torch.float32
    )
    return TransformerBridge(hf, OlmoHybridArchitectureAdapter(bridge_cfg), tokenizer=None)


@pytest.fixture(scope="module", params=[True, False], ids=["neg_eigval", "pos_eigval"])
def models(request):
    hf = _tiny_hf_model(request.param)
    # The bridge rebinds the HF modules it wraps; keep an untouched reference.
    reference = copy.deepcopy(hf)
    return _bridge(hf), reference


@pytest.fixture(scope="module")
def tokens():
    torch.manual_seed(1)
    return torch.randint(2, 97, (2, 9))


def _cache_kwarg(hf_layer: torch.nn.Module) -> str:
    """The linear-attention cache kwarg: ``cache`` on transformers >= 5.24."""
    params = inspect.signature(inspect.unwrap(type(hf_layer).forward)).parameters
    return "cache" if "cache" in params else "cache_params"


def _new_cache(reference: torch.nn.Module):
    adapter_cls = OlmoHybridArchitectureAdapter
    return adapter_cls.create_stateful_cache(
        adapter_cls.__new__(adapter_cls), reference, 2, "cpu", torch.float32
    )


def _layer_states(cache, layer_idx: int) -> list[torch.Tensor]:
    """Every conv and recurrent state tensor ``cache`` holds for one layer."""
    if getattr(cache, "conv_states_q", None) is not None:
        states = [
            cache.conv_states_q[layer_idx],
            cache.conv_states_k[layer_idx],
            cache.conv_states_v[layer_idx],
            cache.recurrent_states[layer_idx],
        ]
        assert all(isinstance(t, torch.Tensor) for t in states)
        return states
    if hasattr(cache, "get_conv_state"):  # transformers >= 5.21
        states = [
            cache.get_conv_state(layer_idx, state_idx=0),
            cache.get_recurrent_state(layer_idx, state_idx=0),
        ]
        assert all(isinstance(t, torch.Tensor) for t in states)
        return states
    layer = cache.layers[layer_idx]
    states = []
    for attr in ("conv_states", "recurrent_states"):
        value = getattr(layer, attr)
        # A tensor, a list of them, or (transformers 5.14 to 5.20) a dict keyed by state index.
        if isinstance(value, dict):
            states.extend(value.values())
        elif isinstance(value, (list, tuple)):
            states.extend(value)
        else:
            states.append(value)
    assert states and all(isinstance(t, torch.Tensor) for t in states)
    return states


def _fired(component: torch.nn.Module, call) -> set[str]:
    fired: set[str] = set()
    handles = [
        getattr(component, name).register_forward_hook(
            lambda _m, _i, _o, name=name: fired.add(name)
        )
        for name in INNER_HOOKS
    ]
    try:
        call()
    finally:
        for handle in handles:
            handle.remove()
    return fired


def test_linear_layers_use_split_conv_family(models):
    bridge, _ = models
    for i in LINEAR_LAYERS:
        assert isinstance(bridge.blocks[i].linear_attn, SeparateProjectionGatedDeltaNetBridge)


def test_property_aliases_resolve(models):
    bridge, reference = models
    component = bridge.blocks[0].linear_attn
    hf_layer = reference.model.layers[0].linear_attn
    for alias, target in SeparateProjectionGatedDeltaNetBridge.property_aliases.items():
        expected = hf_layer.get_parameter(target)
        assert torch.equal(getattr(component, alias), expected), alias


@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_hooked_forward_is_bit_exact(models, layer_idx):
    bridge, reference = models
    torch.manual_seed(2)
    x = torch.randn(2, 7, D_MODEL)
    with torch.no_grad():
        expected = reference.model.layers[layer_idx].linear_attn(x)
        actual = bridge.blocks[layer_idx].linear_attn(x)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_left_padded_prompt_is_bit_exact(models, layer_idx, batch):
    # transformers < 5.15 skips the padding mask for batch 1; later versions always apply it.
    bridge, reference = models
    torch.manual_seed(7)
    x = torch.randn(batch, 7, D_MODEL)
    mask = torch.ones(batch, 7, dtype=torch.long)
    mask[0, :3] = 0
    with torch.no_grad():
        expected = reference.model.layers[layer_idx].linear_attn(x, attention_mask=mask)
        actual = bridge.blocks[layer_idx].linear_attn(x, attention_mask=mask)
    assert torch.equal(actual, expected)


def test_hook_beta_is_kernel_write_strength(models):
    bridge, reference = models
    component = bridge.blocks[0].linear_attn
    x = torch.randn(1, 5, D_MODEL)
    with torch.no_grad():
        _, cache = bridge.run_with_cache(
            torch.randint(2, 97, (1, 5)), names_filter=lambda n: n.endswith("hook_beta")
        )
        hf_layer = reference.model.layers[0].linear_attn
        beta = cache["blocks.0.linear_attn.hook_beta"]
        assert beta.min() >= 0
        upper = 2.0 if hf_layer.allow_neg_eigval else 1.0
        assert beta.max() <= upper
        logit = hf_layer.b_proj(x)
        expected = logit.sigmoid() * upper
        assert torch.equal(component._write_strength(hf_layer, logit), expected)


def test_hook_beta_fires_after_neg_eigval_scaling(tokens):
    bridge = _bridge(_tiny_hf_model(allow_neg_eigval=True))
    with torch.no_grad():
        _, cache = bridge.run_with_cache(tokens)
        for i in LINEAR_LAYERS:
            hf_layer = bridge.blocks[i].linear_attn.original_component
            x = cache[f"blocks.{i}.linear_attn.hook_in"]
            beta = cache[f"blocks.{i}.linear_attn.hook_beta"]
            assert torch.equal(beta, 2 * hf_layer.b_proj(x).sigmoid())
            # Above one only if the hook sees the doubled value, not sigmoid(b).
            assert beta.max() > 1


def test_inner_hooks_fire_on_default_cached_prompt_pass(models, tokens):
    bridge, reference = models
    assert reference.config.use_cache
    with torch.no_grad():
        logits, cache = bridge.run_with_cache(tokens)
        expected = reference(tokens).logits
    for i in LINEAR_LAYERS:
        for hook in INNER_HOOKS:
            assert f"blocks.{i}.linear_attn.{hook}" in cache, (i, hook)
    assert torch.allclose(logits, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_empty_cache_runs_hooked_and_writes_states(models, layer_idx):
    bridge, reference = models
    component = bridge.blocks[layer_idx].linear_attn
    hf_layer = reference.model.layers[layer_idx].linear_attn
    kwarg = _cache_kwarg(hf_layer)
    torch.manual_seed(3)
    x = torch.randn(2, 6, D_MODEL)
    bridge_cache, hf_cache = _new_cache(reference), _new_cache(reference)

    with torch.no_grad():
        expected = hf_layer(x, **{kwarg: hf_cache})
        actual = None

        def run():
            nonlocal actual
            actual = component(x, **{kwarg: bridge_cache})

        fired = _fired(component, run)

    assert fired == set(INNER_HOOKS)
    assert torch.equal(actual, expected)
    for got, want in zip(
        _layer_states(bridge_cache, layer_idx), _layer_states(hf_cache, layer_idx)
    ):
        assert torch.equal(got, want)


@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_filled_cache_runs_native(models, layer_idx):
    bridge, reference = models
    component = bridge.blocks[layer_idx].linear_attn
    hf_layer = reference.model.layers[layer_idx].linear_attn
    kwarg = _cache_kwarg(hf_layer)
    torch.manual_seed(4)
    prompt, step = torch.randn(2, 6, D_MODEL), torch.randn(2, 1, D_MODEL)
    bridge_cache, hf_cache = _new_cache(reference), _new_cache(reference)

    with torch.no_grad():
        component(prompt, **{kwarg: bridge_cache})
        hf_layer(prompt, **{kwarg: hf_cache})
        expected = hf_layer(step, **{kwarg: hf_cache})
        actual = None

        def run():
            nonlocal actual
            actual = component(step, **{kwarg: bridge_cache})

        fired = _fired(component, run)

    assert fired == {"hook_in", "hook_out"}
    assert torch.equal(actual, expected)
    for got, want in zip(
        _layer_states(bridge_cache, layer_idx), _layer_states(hf_cache, layer_idx)
    ):
        assert torch.equal(got, want)
