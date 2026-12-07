"""A tiny from_config OLMo Hybrid and its bridge, for the GatedDeltaNet intervention tests.

No checkpoint or tokenizer download. The prompt length crosses the 64-position
chunk of HF's chunked delta-rule kernel.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from transformers import AutoModelForCausalLM

from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
)
from transformer_lens.model_bridge.supported_architectures.olmo_hybrid import (
    OlmoHybridArchitectureAdapter,
)

LAYER_TYPES = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
LINEAR_LAYERS = [0, 2]
VOCAB_SIZE = 97
D_MODEL = 64
N_K_HEADS = 2
N_V_HEADS = 4
D_K = 16
D_V = 16
PROMPT_LENGTH = 72
# Every inner hook of the family that fires on a prompt pass, in execution order.
INNER_HOOKS = [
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
]


def tiny_hf_model(allow_neg_eigval: bool) -> torch.nn.Module:
    """Return a seeded fp32 OLMo Hybrid with two linear-attention layers."""
    from transformers.models.olmo_hybrid import OlmoHybridConfig

    torch.manual_seed(0)
    cfg = OlmoHybridConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=D_MODEL,
        intermediate_size=128,
        num_hidden_layers=len(LAYER_TYPES),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        pad_token_id=0,
        layer_types=LAYER_TYPES,
        linear_num_key_heads=N_K_HEADS,
        linear_num_value_heads=N_V_HEADS,
        linear_key_head_dim=D_K,
        linear_value_head_dim=D_V,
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


def tiny_bridge(allow_neg_eigval: bool) -> TransformerBridge:
    """Return the tiny OLMo Hybrid wrapped in a TransformerBridge."""
    hf = tiny_hf_model(allow_neg_eigval)
    bridge_cfg = build_bridge_config_from_hf(
        hf.config, "OlmoHybridForCausalLM", "olmo-hybrid-tiny", torch.float32
    )
    return TransformerBridge(hf, OlmoHybridArchitectureAdapter(bridge_cfg), tokenizer=None)


@contextmanager
def scan_mode(bridge: TransformerBridge, eager_scan: bool) -> Iterator[None]:
    """Run the linear layers on the eager scan or the fused kernel, then restore."""
    components = [bridge.blocks[i].linear_attn for i in LINEAR_LAYERS]
    previous = [component.eager_scan for component in components]
    try:
        for component in components:
            component.eager_scan = eager_scan
        yield
    finally:
        for component, value in zip(components, previous):
            component.eager_scan = value


def prompt_tokens() -> torch.Tensor:
    """Return one seeded prompt of ``PROMPT_LENGTH`` tokens."""
    torch.manual_seed(1)
    return torch.randint(2, VOCAB_SIZE, (1, PROMPT_LENGTH))


def max_relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Largest absolute error, divided by the largest expected magnitude."""
    assert actual.shape == expected.shape, f"{actual.shape} != {expected.shape}"
    scale = expected.abs().max().item()
    assert scale > 0, "the expected tensor is all zeros"
    return (actual - expected).abs().max().item() / scale
