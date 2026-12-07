"""Unit tests for the OlmicroArchitectureAdapter.

Download-free: synthetic configs and structural assertions only.
"""

from types import SimpleNamespace

import pytest

from tests.unit.model_bridge.supported_architectures.helpers import make_bridge_cfg
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.factories.architecture_adapter_factory import (
    SUPPORTED_ARCHITECTURES,
)
from transformer_lens.model_bridge.generalized_components import (
    SeparateProjectionGatedDeltaNetBridge,
)
from transformer_lens.model_bridge.supported_architectures.olmicro import (
    OlmicroArchitectureAdapter,
    OlmicroAttentionBridge,
    OlmicroGatedDeltaNetBridge,
)

LAYER_TYPES = ["linear_attention", "full_attention", "linear_attention"]


def _make_cfg() -> TransformerBridgeConfig:
    cfg = make_bridge_cfg(
        "OlmicroForCausalLM",
        d_model=64,
        d_head=16,
        n_layers=3,
        n_heads=4,
        d_mlp=128,
        d_vocab=97,
        n_key_value_heads=4,
    )
    cfg.layer_types = list(LAYER_TYPES)
    return cfg


@pytest.fixture(scope="class")
def adapter() -> OlmicroArchitectureAdapter:
    return OlmicroArchitectureAdapter(_make_cfg())


class TestOlmicroConfig:
    def test_no_positional_encoding(self, adapter):
        assert adapter.cfg.positional_embedding_type == "none"

    def test_layer_kinds_exposed(self, adapter):
        assert adapter.cfg.layer_types == LAYER_TYPES
        assert adapter.cfg.layers_block_type == LAYER_TYPES

    def test_stateful_and_not_foldable(self, adapter):
        assert adapter.cfg.is_stateful is True
        assert adapter.supports_fold_ln is False

    def test_no_bos(self, adapter):
        assert adapter.cfg.default_prepend_bos is False


class TestOlmicroComponentMapping:
    def test_embedding_norm(self, adapter):
        assert adapter.component_mapping["embed_ln"].name == "model.embed_norm"

    def test_peri_norm_slots(self, adapter):
        blocks = adapter.component_mapping["blocks"].submodules
        assert blocks["ln1"].name == "input_layernorm"
        assert blocks["ln1_post"].name == "post_attention_layernorm"
        assert blocks["ln2"].name == "ffn_layernorm"
        assert blocks["ln2_post"].name == "post_feedforward_layernorm"

    def test_mixers_are_optional_per_layer(self, adapter):
        blocks = adapter.component_mapping["blocks"].submodules
        assert blocks["attn"].optional is True
        assert blocks["linear_attn"].optional is True

    def test_linear_attention_uses_split_conv_family(self, adapter):
        linear_attn = adapter.component_mapping["blocks"].submodules["linear_attn"]
        assert isinstance(linear_attn, OlmicroGatedDeltaNetBridge)
        assert isinstance(linear_attn, SeparateProjectionGatedDeltaNetBridge)
        assert linear_attn.name == "linear_attn"

    def test_attention_gate_and_qk_norms(self, adapter):
        attn = adapter.component_mapping["blocks"].submodules["attn"]
        assert isinstance(attn, OlmicroAttentionBridge)
        assert attn.submodules["gate"].name == "attn_gate"
        assert attn.submodules["q_norm"].name == "q_norm"
        assert attn.submodules["k_norm"].name == "k_norm"

    def test_hook_z_is_owned_not_aliased(self, adapter):
        attn = adapter.component_mapping["blocks"].submodules["attn"]
        assert "hook_z" not in attn.hook_aliases
        assert "hook_gate" in attn._hook_registry
        assert "hook_z" in attn._hook_registry


class TestOlmicroRegistration:
    def test_factory_lookup(self):
        assert SUPPORTED_ARCHITECTURES["OlmicroForCausalLM"] is OlmicroArchitectureAdapter

    def test_model_type_detection(self):
        from transformer_lens.model_bridge.sources.transformers import (
            determine_architecture_from_hf_config,
        )

        cfg = SimpleNamespace(model_type="olmicro", architectures=[])
        assert determine_architecture_from_hf_config(cfg) == "OlmicroForCausalLM"
