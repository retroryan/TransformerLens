"""Tiny from_config Olmicro integration tests, with no checkpoint download.

Olmicro's modeling code ships in the ``transformers_plugin`` package, not in
transformers, so these tests skip when the plugin is absent. They build a tiny
random Olmicro with both layer kinds and check forward parity, the attention
hooks around the output gate, and hook writes.
"""

import copy

import pytest
import torch

transformers_plugin = pytest.importorskip("transformers_plugin")

from transformers import AutoModelForCausalLM  # noqa: E402

from transformer_lens.model_bridge.bridge import TransformerBridge  # noqa: E402
from transformer_lens.model_bridge.sources._bridge_builder import (  # noqa: E402
    build_bridge_config_from_hf,
)
from transformer_lens.model_bridge.supported_architectures.olmicro import (  # noqa: E402
    OlmicroArchitectureAdapter,
)

LAYER_TYPES = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
ATTN_LAYERS = [1, 3]
LINEAR_LAYERS = [0, 2]
N_HEADS = 4
D_HEAD = 16


def _tiny_hf_model() -> torch.nn.Module:
    from transformers_plugin.configuration_olmicro import OlmicroConfig

    transformers_plugin.register()
    torch.manual_seed(0)
    cfg = OlmicroConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=len(LAYER_TYPES),
        num_attention_heads=N_HEADS,
        num_key_value_heads=N_HEADS,
        head_dim=D_HEAD,
        layer_types=LAYER_TYPES,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=32,
        pad_token_id=0,
        eos_token_id=1,
    )
    hf = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    # Norm weights start at one; perturb them so the norms are not identities.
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


@pytest.fixture(scope="module")
def hf_model():
    return _tiny_hf_model()


@pytest.fixture(scope="module")
def bridge(hf_model):
    # The bridge rebinds the HF modules it wraps; keep hf_model as an untouched reference.
    return _bridge(copy.deepcopy(hf_model))


@pytest.fixture(scope="module")
def tokens():
    torch.manual_seed(1)
    return torch.randint(2, 97, (2, 9))


@pytest.fixture(scope="module")
def cache(bridge, tokens):
    with torch.no_grad():
        _, c = bridge.run_with_cache(tokens)
    return c


def _heads(t: torch.Tensor) -> torch.Tensor:
    """Split a flat [batch, pos, n_heads * d_head] tensor into heads."""
    return t.view(*t.shape[:-1], N_HEADS, D_HEAD) if t.ndim == 3 else t


class TestOlmicroTinyStructure:
    def test_layer_kinds_in_config(self, bridge):
        assert bridge.cfg.layer_types == LAYER_TYPES
        assert bridge.cfg.layers_block_type == LAYER_TYPES
        assert bridge.cfg.positional_embedding_type == "none"

    def test_mixers_bound_per_layer(self, bridge):
        for i in ATTN_LAYERS:
            assert "attn" in bridge.blocks[i]._modules
            assert "linear_attn" not in bridge.blocks[i]._modules
        for i in LINEAR_LAYERS:
            assert "linear_attn" in bridge.blocks[i]._modules
            assert "attn" not in bridge.blocks[i]._modules


class TestOlmicroTinyParity:
    def test_logits_match_hf(self, bridge, hf_model, tokens):
        with torch.no_grad():
            expected = hf_model(tokens).logits
            actual = bridge(tokens)
        assert torch.allclose(actual, expected, atol=1e-5, rtol=0)

    def test_compatibility_mode_without_processing(self, hf_model, tokens, cache):
        compat = _bridge(copy.deepcopy(hf_model))
        compat.enable_compatibility_mode(disable_warnings=True, no_processing=True)
        with torch.no_grad():
            expected = hf_model(tokens).logits
            logits, compat_cache = compat.run_with_cache(tokens)
        assert torch.allclose(logits, expected, atol=1e-5, rtol=0)
        for i in ATTN_LAYERS:
            name = f"blocks.{i}.attn.hook_z"
            assert torch.allclose(compat_cache[name], cache[name], atol=1e-6, rtol=0)


class TestOlmicroTinyAttentionHooks:
    @pytest.mark.parametrize("layer", ATTN_LAYERS)
    def test_pattern_rows_sum_to_one(self, cache, layer):
        pattern = cache[f"blocks.{layer}.attn.hook_pattern"]
        assert torch.allclose(pattern.sum(-1), torch.ones_like(pattern.sum(-1)), atol=1e-5)

    @pytest.mark.parametrize("layer", ATTN_LAYERS)
    def test_z_is_pattern_times_values(self, cache, layer):
        pattern = cache[f"blocks.{layer}.attn.hook_pattern"]
        values = cache[f"blocks.{layer}.attn.hook_v"]
        z = cache[f"blocks.{layer}.attn.hook_z"]
        expected = torch.einsum("bhqk,bkhd->bqhd", pattern, values)
        assert z.shape == expected.shape
        assert torch.allclose(z, expected, atol=1e-5, rtol=0)

    @pytest.mark.parametrize("layer", ATTN_LAYERS)
    def test_gate_sits_between_z_and_output_projection(self, cache, layer):
        z = cache[f"blocks.{layer}.attn.hook_z"]
        gate_logits = _heads(cache[f"blocks.{layer}.attn.hook_gate"])
        gated = cache[f"blocks.{layer}.attn.o.hook_in"]
        assert torch.allclose(gated, z * torch.sigmoid(gate_logits), atol=1e-6, rtol=0)

    @pytest.mark.parametrize("layer", ATTN_LAYERS)
    def test_per_head_outputs_sum_to_projection(self, bridge, cache, layer):
        w_o = bridge.blocks[layer].attn.o.original_component.weight
        w_o_heads = w_o.view(w_o.shape[0], N_HEADS, D_HEAD)
        z = cache[f"blocks.{layer}.attn.hook_z"]
        per_head = torch.einsum("bqhd,mhd->bqhm", z, w_o_heads)
        # Pre-gate z through W_O, head by head, sums to W_O applied to pre-gate z.
        pre_gate_out = z.flatten(-2) @ w_o.T
        assert torch.allclose(per_head.sum(-2), pre_gate_out, atol=1e-5, rtol=0)
        # Gated z through W_O sums to the attention output that enters the residual.
        gated = cache[f"blocks.{layer}.attn.o.hook_in"]
        gated_per_head = torch.einsum("bqhd,mhd->bqhm", gated, w_o_heads)
        attn_out = cache[f"blocks.{layer}.attn.hook_out"]
        assert torch.allclose(gated_per_head.sum(-2), attn_out, atol=1e-5, rtol=0)

    def test_hook_result_sums_to_gated_output(self, hf_model, tokens, cache):
        result_bridge = _bridge(copy.deepcopy(hf_model))
        result_bridge.set_use_attn_result(True)
        with torch.no_grad():
            _, result_cache = result_bridge.run_with_cache(tokens)
        for layer in ATTN_LAYERS:
            result = result_cache[f"blocks.{layer}.attn.hook_result"]
            attn_out = cache[f"blocks.{layer}.attn.hook_out"]
            assert torch.allclose(result.sum(-2), attn_out, atol=1e-5, rtol=0)

    @pytest.mark.parametrize("layer", [*ATTN_LAYERS, *LINEAR_LAYERS])
    def test_attn_out_is_post_norm_output(self, cache, layer):
        assert torch.equal(
            cache[f"blocks.{layer}.hook_attn_out"], cache[f"blocks.{layer}.ln1_post.hook_out"]
        )


class TestOlmicroTinyHookWrites:
    @pytest.mark.parametrize(
        "hook_name",
        [
            "blocks.1.attn.hook_z",
            "blocks.1.attn.hook_gate",
            "blocks.0.linear_attn.hook_out",
            "hook_embed",
        ],
    )
    def test_canary_write_changes_logits(self, bridge, tokens, hook_name):
        def canary(tensor, hook):
            return tensor + 1.0

        with torch.no_grad():
            clean = bridge(tokens)
            patched = bridge.run_with_hooks(tokens, fwd_hooks=[(hook_name, canary)])
        assert (patched - clean).abs().max() > 1e-3
