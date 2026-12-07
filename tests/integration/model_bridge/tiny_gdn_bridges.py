"""The tiny GatedDeltaNet bridges the intervention tests run on.

Both models have linear-attention layers 0 and 2, two key heads and four value
heads, so the GQA expansion repeats each key head twice. Olmicro's modeling
code ships in the ``transformers_plugin`` package; its cases skip when the
plugin is absent, and the OLMo Hybrid cases still run.
"""

from collections.abc import Callable

import pytest
import torch
from transformers import AutoModelForCausalLM

from tests.integration.model_bridge.tiny_olmo_hybrid import (
    LAYER_TYPES,
    VOCAB_SIZE,
    tiny_bridge,
)
from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
)


def tiny_olmicro_bridge(allow_neg_eigval: bool) -> TransformerBridge:
    """Return the gqa variant of test_olmicro_separate_projection_gdn.py in a bridge.

    Skips the calling test when ``transformers_plugin`` is not installed.
    """
    transformers_plugin = pytest.importorskip("transformers_plugin")
    from transformers_plugin.configuration_olmicro import OlmicroConfig

    from transformer_lens.model_bridge.supported_architectures.olmicro import (
        OlmicroArchitectureAdapter,
    )

    transformers_plugin.register()
    torch.manual_seed(0)
    cfg = OlmicroConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=len(LAYER_TYPES),
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        layer_types=LAYER_TYPES,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=32,
        linear_allow_neg_eigval=allow_neg_eigval,
        pad_token_id=0,
        eos_token_id=1,
    )
    hf = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    # Norm weights start at one; perturb them so the gated output norm is not an identity.
    with torch.no_grad():
        for name, param in hf.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.add_(0.3 * torch.randn_like(param))
    bridge_cfg = build_bridge_config_from_hf(
        hf.config, "OlmicroForCausalLM", "olmicro-tiny", torch.float32
    )
    return TransformerBridge(hf, OlmicroArchitectureAdapter(bridge_cfg), tokenizer=None)


TINY_BRIDGES: dict[str, Callable[[bool], TransformerBridge]] = {
    "olmo_hybrid": tiny_bridge,
    "olmicro": tiny_olmicro_bridge,
}

# One fixture parameter per model and write-strength range: (model, allow_neg_eigval).
BRIDGE_CASES = [
    pytest.param((model, allow_neg_eigval), id=f"{model}-{eigval}")
    for model in TINY_BRIDGES
    for allow_neg_eigval, eigval in ((True, "neg_eigval"), (False, "pos_eigval"))
]


def tiny_gdn_bridge(case: tuple[str, bool]) -> TransformerBridge:
    """Build the bridge for one ``BRIDGE_CASES`` parameter."""
    model, allow_neg_eigval = case
    return TINY_BRIDGES[model](allow_neg_eigval)
