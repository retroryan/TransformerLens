"""Olmicro linear attention through the split-convolution GatedDeltaNet family.

Builds tiny from_config Olmicro models (no checkpoint download) and pins each
recurrent layer's hooked forward bit-exact against the plugin's own
OlmicroGatedDeltaNet, with and without the model's cache. Also checks that a
layer whose kernels, convolutions or output norm came from
flash-linear-attention is refused when the bridge binds it.

Olmicro's modeling code ships in the ``transformers_plugin`` package, so these
tests skip when the plugin is absent.
"""

import copy
import functools
import inspect
import sys

import pytest
import torch

transformers_plugin = pytest.importorskip("transformers_plugin")

from transformers import AutoModelForCausalLM  # noqa: E402

from transformer_lens.model_bridge.bridge import TransformerBridge  # noqa: E402
from transformer_lens.model_bridge.generalized_components import (  # noqa: E402
    SeparateProjectionGatedDeltaNetBridge,
)
from transformer_lens.model_bridge.sources._bridge_builder import (  # noqa: E402
    build_bridge_config_from_hf,
)
from transformer_lens.model_bridge.supported_architectures.olmicro import (  # noqa: E402
    OlmicroArchitectureAdapter,
    OlmicroGatedDeltaNetBridge,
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
# The tiny fixture of test_olmicro_tiny.py, and a variant with more value heads than key heads.
LINEAR_HEADS = {"tiny": (2, 2), "gqa": (2, 4)}


def _tiny_hf_model(linear_heads: tuple[int, int] = LINEAR_HEADS["tiny"]) -> torch.nn.Module:
    from transformers_plugin.configuration_olmicro import OlmicroConfig

    transformers_plugin.register()
    n_key_heads, n_value_heads = linear_heads
    torch.manual_seed(0)
    cfg = OlmicroConfig(
        vocab_size=97,
        hidden_size=D_MODEL,
        intermediate_size=128,
        num_hidden_layers=len(LAYER_TYPES),
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        layer_types=LAYER_TYPES,
        linear_num_key_heads=n_key_heads,
        linear_num_value_heads=n_value_heads,
        linear_key_head_dim=16,
        linear_value_head_dim=32,
        pad_token_id=0,
        eos_token_id=1,
    )
    hf = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    # Norm weights start at one; perturb them so the gated output norm is not an identity.
    with torch.no_grad():
        for name, param in hf.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.add_(0.3 * torch.randn_like(param))
    return hf


def _bridge(hf: torch.nn.Module) -> TransformerBridge:
    bridge_cfg = build_bridge_config_from_hf(
        hf.config, "OlmicroForCausalLM", "olmicro-tiny", torch.float32
    )
    return TransformerBridge(hf, OlmicroArchitectureAdapter(bridge_cfg), tokenizer=None)


@pytest.fixture(scope="module", params=list(LINEAR_HEADS), ids=list(LINEAR_HEADS))
def models(request):
    hf = _tiny_hf_model(LINEAR_HEADS[request.param])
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
    adapter_cls = OlmicroArchitectureAdapter
    return adapter_cls.create_stateful_cache(
        adapter_cls.__new__(adapter_cls), reference, 2, "cpu", torch.float32
    )


def _layer_states(cache, layer_idx: int) -> list[torch.Tensor]:
    """The q/k/v conv states and the recurrent state ``cache`` holds for one layer."""
    states = [
        cache.conv_states_q[layer_idx],
        cache.conv_states_k[layer_idx],
        cache.conv_states_v[layer_idx],
        cache.recurrent_states[layer_idx],
    ]
    assert all(isinstance(t, torch.Tensor) for t in states)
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
        component = bridge.blocks[i].linear_attn
        assert isinstance(component, OlmicroGatedDeltaNetBridge)
        assert isinstance(component, SeparateProjectionGatedDeltaNetBridge)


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


def test_each_layer_is_bit_exact_inside_the_model(models, tokens):
    # Each layer's hooked output equals HF's layer on the same input, in a full default pass.
    bridge, reference = models
    with torch.no_grad():
        _, cache = bridge.run_with_cache(tokens)
        for i in LINEAR_LAYERS:
            x = cache[f"blocks.{i}.linear_attn.hook_in"]
            expected = reference.model.layers[i].linear_attn(x)
            assert torch.equal(cache[f"blocks.{i}.linear_attn.hook_out"], expected), i


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_left_padded_prompt_is_bit_exact(models, layer_idx, batch):
    # Olmicro's own helper leaves batch-1 inputs unmasked; the bridge must call it too.
    bridge, reference = models
    torch.manual_seed(7)
    x = torch.randn(batch, 7, D_MODEL)
    mask = torch.ones(batch, 7, dtype=torch.long)
    mask[0, :3] = 0
    with torch.no_grad():
        expected = reference.model.layers[layer_idx].linear_attn(x, attention_mask=mask)
        actual = bridge.blocks[layer_idx].linear_attn(x, attention_mask=mask)
    assert torch.equal(actual, expected)


def test_padding_mask_uses_the_plugins_helper(models):
    bridge, _ = models
    hf_layer = bridge.blocks[0].linear_attn.original_component
    modeling = sys.modules[type(hf_layer).__module__]
    assert callable(getattr(modeling, "apply_mask_to_padding_states", None))


def test_hook_beta_fires_after_neg_eigval_scaling(models, tokens):
    bridge, _ = models
    with torch.no_grad():
        _, cache = bridge.run_with_cache(tokens)
        for i in LINEAR_LAYERS:
            hf_layer = bridge.blocks[i].linear_attn.original_component
            assert hf_layer.allow_neg_eigval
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


class TestFastPathRefused:
    """Each of the four parts the plugin swaps for flash-linear-attention is checked."""

    @staticmethod
    def _swap(hf: torch.nn.Module, part: str) -> None:
        layer = hf.model.layers[0].linear_attn
        modeling = sys.modules[type(layer).__module__]
        if part in ("chunk_gated_delta_rule", "recurrent_gated_delta_rule"):
            torch_fn = getattr(layer, part)
            # A stand-in fast kernel: same results, different callable.
            setattr(layer, part, lambda *args, **kwargs: torch_fn(*args, **kwargs))
        elif part.endswith("_conv1d"):
            conv = getattr(layer, part)

            class FastShortConvolution(modeling.OlmicroShortConvolution):
                pass

            setattr(
                layer,
                part,
                FastShortConvolution(conv.hidden_size, conv.conv_kernel_size, bias=False),
            )
        else:

            class FastRMSNormGated(modeling.OlmicroRMSNormGated):
                pass

            layer.o_norm = FastRMSNormGated(layer.head_v_dim, eps=1e-5)

    def test_torch_path_binds(self):
        hf = _tiny_hf_model()
        layer = hf.model.layers[0].linear_attn
        modeling = sys.modules[type(layer).__module__]
        assert layer.chunk_gated_delta_rule is modeling.torch_chunk_gated_delta_rule
        assert layer.recurrent_gated_delta_rule is modeling.torch_recurrent_gated_delta_rule
        _bridge(hf)

    @pytest.mark.parametrize(
        "part",
        [
            "chunk_gated_delta_rule",
            "recurrent_gated_delta_rule",
            "q_conv1d",
            "k_conv1d",
            "v_conv1d",
            "o_norm",
        ],
    )
    def test_swapped_part_is_refused(self, part):
        hf = _tiny_hf_model()
        self._swap(hf, part)
        with pytest.raises(
            RuntimeError, match=f"not on the plugin's PyTorch path:\n  {part}: found"
        ):
            _bridge(hf)

    @pytest.mark.parametrize("kernel", ["chunk_gated_delta_rule", "recurrent_gated_delta_rule"])
    def test_kernel_with_the_torch_name_is_refused(self, kernel):
        """The kernels are checked by identity: a stand-in carrying the torch kernel's
        name, module and qualified name is still refused."""
        hf = _tiny_hf_model()
        layer = hf.model.layers[0].linear_attn
        torch_fn = getattr(layer, kernel)

        @functools.wraps(torch_fn)
        def stand_in(*args, **kwargs):
            return torch_fn(*args, **kwargs)

        assert stand_in.__name__ == torch_fn.__name__
        assert stand_in.__qualname__ == torch_fn.__qualname__
        setattr(layer, kernel, stand_in)
        with pytest.raises(
            RuntimeError, match=f"  {kernel}: found .*\\(a different object with the same name\\)"
        ):
            _bridge(hf)

    def test_error_names_every_swapped_part(self):
        hf = _tiny_hf_model()
        parts = ["chunk_gated_delta_rule", "recurrent_gated_delta_rule", "q_conv1d", "o_norm"]
        for part in parts:
            self._swap(hf, part)
        with pytest.raises(RuntimeError) as refused:
            _bridge(hf)
        named = [line.split(":")[0].strip() for line in str(refused.value).splitlines()[1:-1]]
        assert named == parts

    def test_error_names_found_and_expected_and_fla_only_as_likely_cause(self):
        """A wrapped torch kernel is refused, without claiming FLA is installed."""
        hf = _tiny_hf_model()
        layer = hf.model.layers[0].linear_attn
        layer.chunk_gated_delta_rule = functools.partial(layer.chunk_gated_delta_rule)
        with pytest.raises(RuntimeError) as refused:
            _bridge(hf)
        message = str(refused.value)
        modeling_name = type(layer).__module__
        assert (
            "  chunk_gated_delta_rule: found functools.partial(<function "
            "torch_chunk_gated_delta_rule"
        ) in message
        assert f"expected {modeling_name}.torch_chunk_gated_delta_rule\n" in message
        assert "likely cause is flash-linear-attention" in message
        assert "Uninstall" not in message

    def test_unknown_layer_class_is_refused(self):
        hf = _tiny_hf_model()
        layer = hf.model.layers[0].linear_attn
        hf.model.layers[0].linear_attn = torch.nn.Sequential(layer)
        with pytest.raises(RuntimeError, match="not an OlmicroGatedDeltaNet"):
            _bridge(hf)
