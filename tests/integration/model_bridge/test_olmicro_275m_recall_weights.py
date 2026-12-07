"""Exact recall weights on the Olmicro 275M checkpoint.

On every linear-attention layer of ``allenai/olmicro-275m-base``, the recall
weights times the values must reproduce the fp32 recurrence output, and the
final state unrolled from the returned keys must match the recurrent state in
the HF model's own cache. Checked at ``main`` and stage 1 steps 0, 1000 and
2000, one revision loaded at a time. The longest prompt crosses the chunked
kernel's 64-position chunk.

Marked slow: it loads the 275M checkpoint. Olmicro's modeling code ships in the
``transformers_plugin`` package, so these tests skip when the plugin is absent.
"""

import gc

import pytest
import torch

transformers_plugin = pytest.importorskip("transformers_plugin")

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from tests.integration.model_bridge.test_gated_delta_net_recall_weights import (  # noqa: E402
    _relative_error,
    _unrolled_final_state,
)
from tests.integration.model_bridge.test_olmicro_separate_projection_gdn import (  # noqa: E402
    _layer_states,
)
from transformer_lens.model_bridge.bridge import TransformerBridge  # noqa: E402
from transformer_lens.model_bridge.sources._bridge_builder import (  # noqa: E402
    build_bridge_config_from_hf,
)
from transformer_lens.model_bridge.supported_architectures.olmicro import (  # noqa: E402
    OlmicroArchitectureAdapter,
    OlmicroGatedDeltaNetBridge,
)

pytestmark = pytest.mark.slow

REPO = "allenai/olmicro-275m-base"
# Pinned commits, so a moved branch cannot change what is checked.
REVISIONS = {
    "main": "04437a6ce781aa9fbd3063f74d372cf7e1999c06",
    "stage1-step0000000": "db0d4dcf9141d4ecac7efbab38649c38cf0c2a4f",
    "stage1-step0001000": "a4efcc69465d60cdc51c7f72353e90e65dee8a5e",
    "stage1-step0002000": "f42b541910df20f3d5dcb50b3c72a9524ac0ab84",
}
LINEAR_LAYERS = [0, 1, 2, 3, 5, 6, 7, 8]
PROMPTS = [
    "The capital of France is Paris. The capital of Germany is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Alice gave Bob a book. Later, Bob gave the book back to",
    "In 1969, Neil Armstrong became the first person to walk on the",
    "The quick brown fox jumps over the lazy dog. " * 8,
]
# Both bounds compare float64 sums with fp32 kernel outputs.
RECALL_VS_RECURRENCE_OUT = 2e-6
UNROLLED_VS_HF_STATE = 2e-6


@pytest.fixture(scope="module", params=list(REVISIONS), ids=list(REVISIONS))
def revision_runs(request):
    """Each prompt's bridge cache and HF recurrent states, for one revision.

    Module scope with one param at a time: pytest tears down this revision's
    model before it loads the next.
    """
    transformers_plugin.register()
    sha = REVISIONS[request.param]
    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=sha)
    hf = AutoModelForCausalLM.from_pretrained(REPO, revision=sha, dtype=torch.float32).eval()
    layer_types = hf.config.layer_types
    assert [i for i, kind in enumerate(layer_types) if kind == "linear_attention"] == LINEAR_LAYERS

    token_runs = [tokenizer(prompt, return_tensors="pt").input_ids for prompt in PROMPTS]
    # The bridge rebinds the HF modules it wraps, so read HF's own cache first.
    with torch.no_grad():
        hf_states = []
        for tokens in token_runs:
            hf_cache = hf(tokens, use_cache=True).past_key_values
            hf_states.append({i: _layer_states(hf_cache, i)[-1].double() for i in LINEAR_LAYERS})
        bridge_cfg = build_bridge_config_from_hf(
            hf.config, "OlmicroForCausalLM", REPO, torch.float32
        )
        bridge = TransformerBridge(hf, OlmicroArchitectureAdapter(bridge_cfg), tokenizer=None)
        caches = [bridge.run_with_cache(tokens)[1] for tokens in token_runs]

    yield bridge, caches, hf_states

    del bridge, hf, caches, hf_states
    gc.collect()


@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_recall_weights_reproduce_recurrence_out(revision_runs, layer_idx, record_property):
    bridge, caches, _ = revision_runs
    component = bridge.blocks[layer_idx].linear_attn
    assert isinstance(component, OlmicroGatedDeltaNetBridge)
    prefix = f"blocks.{layer_idx}.linear_attn"

    errors = []
    for cache in caches:
        recall = component.compute_recall_weights(cache, layer_idx)
        value = cache[f"{prefix}.hook_v"].double()
        unrolled = torch.einsum("bhts,bshd->bthd", recall.weights, value)
        errors.append(_relative_error(unrolled, cache[f"{prefix}.hook_recurrence_out"].double()))

    record_property("max_relative_error", max(errors))
    assert max(errors) < RECALL_VS_RECURRENCE_OUT


@pytest.mark.parametrize("layer_idx", LINEAR_LAYERS)
def test_unrolled_final_state_matches_hf_cache(revision_runs, layer_idx, record_property):
    bridge, caches, hf_states = revision_runs
    component = bridge.blocks[layer_idx].linear_attn
    prefix = f"blocks.{layer_idx}.linear_attn"

    errors = []
    for cache, states in zip(caches, hf_states):
        recall = component.compute_recall_weights(cache, layer_idx)
        value = cache[f"{prefix}.hook_v"].double()
        beta = cache[f"{prefix}.hook_beta"].double()
        g = cache[f"{prefix}.hook_log_decay"].double()
        unrolled = _unrolled_final_state(recall.key[0], value[0], beta[0], g[0])
        errors.append(_relative_error(unrolled, states[layer_idx][0]))

    record_property("max_relative_error", max(errors))
    assert max(errors) < UNROLLED_VS_HF_STATE
