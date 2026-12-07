"""Olmicro 275M recurrent-layer parity on the split-convolution family, offline, fp32, CPU.

For each revision, one at a time, freeing each model before the next:

1. Load the Hugging Face model and run every prompt through it unbridged. Record
   the logits, and each recurrent layer's input and output through a forward hook.
2. Bridge that model with ``boot_transformers``. Each recurrent layer is
   ``torch.equal`` to the plugin's ``OlmicroGatedDeltaNet`` two ways: the bridge
   layer on HF's recorded input gives HF's recorded output, and HF's layer on the
   bridge's ``hook_in`` gives the bridge's ``hook_out``. Compare the bridge's
   whole-model logits with HF's, and again in compatibility mode with no weight
   processing, as NeuroCarto runs it.
3. Load the model again and bridge it with the adapter's previous opaque
   recurrent layers, then install NeuroCarto's recurrent hooks as its loader
   does. NeuroCarto's ``q`` and ``k`` are the normalized ones the kernel reads, so
   the family's ``hook_q`` and ``hook_k`` get ``x * rsqrt(sum(x**2) + 1e-6)``, and
   ``q`` also gets ``1/sqrt(d_k)``, before the comparison. The two bridges' logits
   must be ``torch.equal``: the switch changes no number the model computes.

The whole-model logit difference against HF has today's value as its ceiling:
NeuroCarto's loader parity records 4.005e-5 on main, which the proposal rounds
to 4.0e-5. Logits ``torch.equal`` to the opaque layout's are that ceiling held
exactly, so the check is the equality, and the difference is reported beside it.
It comes from the rest of the TransformerLens path, not the recurrent layers,
which are bit exact.

Needs the Olmicro plugin, the checkpoints in the local HF cache, and NeuroCarto's
source tree for step 3 (read only; set NEUROCARTO_SRC, default
``../neurocarto-olmicro-load/src``). Run from the repo root:

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/olmicro_gdn_parity.py
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"

import contextlib
import gc
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import transformers
import transformers_plugin
from transformers import AutoModelForCausalLM, AutoTokenizer

from transformer_lens.factories.architecture_adapter_factory import (
    ArchitectureAdapterFactory,
)
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.supported_architectures.olmicro import (
    OlmicroArchitectureAdapter,
    OlmicroGatedDeltaNetBridge,
)

REPO = "allenai/olmicro-275m-base"
# The commits NeuroCarto's loader parity check pins.
REVISIONS = {
    "main": "04437a6ce781aa9fbd3063f74d372cf7e1999c06",
    "stage1-step0000000": "db0d4dcf9141d4ecac7efbab38649c38cf0c2a4f",
    "stage1-step0001000": "a4efcc69465d60cdc51c7f72353e90e65dee8a5e",
    "stage1-step0002000": "f42b541910df20f3d5dcb50b3c72a9524ac0ab84",
}
# NeuroCarto's loader parity prompts. The last is longer than the 64-position chunk.
PROMPTS = [
    "The capital of France is Paris. The capital of Germany is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Alice gave Bob a book. Later, Bob gave the book back to",
    "In 1969, Neil Armstrong became the first person to walk on the",
    "The quick brown fox jumps over the lazy dog. " * 8,
]
L2NORM_EPS = 1e-6
# NeuroCarto quantity -> the family hook it is compared with.
FAMILY_HOOKS = {
    "q": "hook_q",
    "k": "hook_k",
    "v": "hook_v",
    "beta": "hook_beta",
    "g": "hook_log_decay",
    "recurrence_out": "hook_recurrence_out",
}
NEUROCARTO_SRC = Path(
    os.environ.get(
        "NEUROCARTO_SRC",
        Path(__file__).resolve().parents[2] / "neurocarto-olmicro-load" / "src",
    )
)


@dataclass
class RevisionResult:
    name: str
    recurrent_layers: list[int]
    layers_equal_hf_input: dict[int, bool] = field(default_factory=dict)
    layers_equal_bridge_input: dict[int, bool] = field(default_factory=dict)
    logit_diff: float = 0.0
    compat_logit_diff: float = 0.0
    argmax_equal: bool = True
    logits_equal_opaque: bool = True
    hooked_equal: dict[str, bool] = field(default_factory=dict)
    hooked_diff: dict[str, float] = field(default_factory=dict)


def load_hf(sha: str) -> Any:
    return AutoModelForCausalLM.from_pretrained(
        REPO, revision=sha, dtype=torch.float32, trust_remote_code=False
    ).eval()


def l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + L2NORM_EPS)


def record_hf_pass(
    hf: Any, ids: torch.Tensor, layers: list[int]
) -> tuple[torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """Run HF unbridged; return its logits and each recurrent layer's (input, output)."""
    records: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def recorder(layer: int):
        def hook(_module, args, kwargs, output):
            hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            records[layer] = (hidden.detach().clone(), output.detach().clone())

        return hook

    handles = [
        hf.model.layers[i].linear_attn.register_forward_hook(recorder(i), with_kwargs=True)
        for i in layers
    ]
    try:
        with torch.no_grad():
            logits = hf(ids, use_cache=True).logits[0]
    finally:
        for handle in handles:
            handle.remove()
    return logits, records


class _OpaqueRecurrentOlmicroAdapter(OlmicroArchitectureAdapter):
    """The Olmicro adapter as NeuroCarto loads it: recurrent layers as one opaque block."""

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        assert self.component_mapping is not None
        blocks = self.component_mapping["blocks"]
        assert blocks.submodules is not None
        blocks.submodules["linear_attn"] = GeneralizedComponent(name="linear_attn", optional=True)


@contextlib.contextmanager
def opaque_recurrent_adapter() -> Iterator[None]:
    adapters = ArchitectureAdapterFactory._adapters
    previous = adapters["OlmicroForCausalLM"]
    adapters["OlmicroForCausalLM"] = _OpaqueRecurrentOlmicroAdapter
    try:
        yield
    finally:
        adapters["OlmicroForCausalLM"] = previous


def family_pass(
    result: RevisionResult, sha: str, tokenized: list[torch.Tensor]
) -> tuple[list[dict[str, torch.Tensor]], list[torch.Tensor]]:
    """Steps 1 and 2. Return the family's hooked values and compatibility-mode
    logits per prompt for step 3."""
    hf = load_hf(sha)
    layers = result.recurrent_layers
    hf_runs = [record_hf_pass(hf, ids, layers) for ids in tokenized]
    bridge = TransformerBridge.boot_transformers(REPO, hf_model=hf, revision=sha)
    for i in layers:
        assert isinstance(bridge.blocks[i].linear_attn, OlmicroGatedDeltaNetBridge), i

    hooked: list[dict[str, torch.Tensor]] = []
    with torch.no_grad():
        for ids, (hf_logits, records) in zip(tokenized, hf_runs):
            logits, cache = bridge.run_with_cache(
                ids, names_filter=lambda name: ".linear_attn." in name
            )
            logits = logits[0]
            result.logit_diff = max(result.logit_diff, (logits - hf_logits).abs().max().item())
            result.argmax_equal &= torch.equal(logits.argmax(-1), hf_logits.argmax(-1))
            for i in layers:
                component = bridge.blocks[i].linear_attn
                hf_in, hf_out = records[i]
                from_hf_input = torch.equal(component(hf_in), hf_out)
                bridge_in = cache[f"blocks.{i}.linear_attn.hook_in"]
                from_bridge_input = torch.equal(
                    component.original_component(bridge_in),
                    cache[f"blocks.{i}.linear_attn.hook_out"],
                )
                result.layers_equal_hf_input[i] = (
                    result.layers_equal_hf_input.get(i, True) and from_hf_input
                )
                result.layers_equal_bridge_input[i] = (
                    result.layers_equal_bridge_input.get(i, True) and from_bridge_input
                )
            hooked.append(
                {
                    f"{i}.{hook}": cache[f"blocks.{i}.linear_attn.{hook}"]
                    for i in layers
                    for hook in FAMILY_HOOKS.values()
                }
            )
        bridge.enable_compatibility_mode(disable_warnings=True, no_processing=True)
        compat_logits = []
        for ids, (hf_logits, _) in zip(tokenized, hf_runs):
            logits = bridge(ids)[0]
            compat_logits.append(logits)
            result.compat_logit_diff = max(
                result.compat_logit_diff, (logits - hf_logits).abs().max().item()
            )
    del bridge, hf, hf_runs
    gc.collect()
    return hooked, compat_logits


def normalized_family_value(quantity: str, value: torch.Tensor, n_value_heads: int) -> torch.Tensor:
    """The family hook's value in NeuroCarto's form: per value head, q and k normalized."""
    if quantity in ("q", "k") and value.shape[2] < n_value_heads:
        value = value.repeat_interleave(n_value_heads // value.shape[2], dim=2)
    if quantity == "q":
        return l2norm(value) * value.shape[-1] ** -0.5
    if quantity == "k":
        return l2norm(value)
    return value


def neurocarto_pass(
    result: RevisionResult,
    sha: str,
    tokenized: list[torch.Tensor],
    family: list[dict[str, torch.Tensor]],
    family_logits: list[torch.Tensor],
) -> None:
    """Step 3: NeuroCarto's capture on the opaque layout against the family's hooks."""
    sys.path.insert(0, str(NEUROCARTO_SRC))
    from neurocarto.bridge.recurrent_hooks import (
        RecurrentQuantity,
        install_recurrent_hooks,
        recurrent_hook_name,
    )

    hf = load_hf(sha)
    n_value_heads = hf.config.linear_num_value_heads
    with opaque_recurrent_adapter():
        bridge = TransformerBridge.boot_transformers(REPO, hf_model=hf, revision=sha)
    install_recurrent_hooks(bridge, result.recurrent_layers)
    bridge.enable_compatibility_mode(disable_warnings=True, no_processing=True)
    with torch.no_grad():
        for ids, family_values, expected_logits in zip(tokenized, family, family_logits):
            logits, cache = bridge.run_with_cache(ids)
            result.logits_equal_opaque &= torch.equal(logits[0], expected_logits)
            for i in result.recurrent_layers:
                for quantity, hook in FAMILY_HOOKS.items():
                    expected = cache[recurrent_hook_name(i, RecurrentQuantity(quantity))]
                    actual = normalized_family_value(
                        quantity, family_values[f"{i}.{hook}"], n_value_heads
                    )
                    equal = actual.shape == expected.shape and torch.equal(actual, expected)
                    diff = (actual - expected).abs().max().item()
                    result.hooked_equal[quantity] = (
                        result.hooked_equal.get(quantity, True) and equal
                    )
                    result.hooked_diff[quantity] = max(result.hooked_diff.get(quantity, 0.0), diff)
    del bridge, hf
    gc.collect()


def check_revision(name: str, sha: str) -> RevisionResult:
    print(f"== {name} ({sha[:8]})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=sha, trust_remote_code=False)
    tokenized = [tokenizer(prompt, return_tensors="pt").input_ids for prompt in PROMPTS]
    config = transformers.AutoConfig.from_pretrained(REPO, revision=sha, trust_remote_code=False)
    result = RevisionResult(
        name=name,
        recurrent_layers=[
            i for i, kind in enumerate(config.layer_types) if kind == "linear_attention"
        ],
    )
    family, family_logits = family_pass(result, sha, tokenized)
    neurocarto_pass(result, sha, tokenized, family, family_logits)
    del family, family_logits
    gc.collect()

    equal_hf = all(result.layers_equal_hf_input.values())
    equal_bridge = all(result.layers_equal_bridge_input.values())
    print(f"  tokens={[ids.shape[1] for ids in tokenized]}")
    print(f"  recurrent layers={result.recurrent_layers}")
    print(f"  per-layer torch.equal, bridge layer on HF input:   {result.layers_equal_hf_input}")
    print(
        f"  per-layer torch.equal, HF layer on bridge input:   {result.layers_equal_bridge_input}"
    )
    print(
        f"  max|logit diff| default={result.logit_diff!r} "
        f"compat(no_processing)={result.compat_logit_diff:.3e} "
        f"argmax_equal={result.argmax_equal}"
    )
    print(f"  logits torch.equal to the opaque layout: {result.logits_equal_opaque}")
    for quantity in FAMILY_HOOKS:
        print(
            f"  hooked {quantity:>14} vs NeuroCarto: torch.equal={result.hooked_equal[quantity]} "
            f"max|diff|={result.hooked_diff[quantity]:.3e}"
        )
    status = (
        "PASS"
        if equal_hf
        and equal_bridge
        and result.logits_equal_opaque
        and all(result.hooked_equal.values())
        else "FAIL"
    )
    print(f"  {status}", flush=True)
    return result


def main() -> None:
    torch.set_grad_enabled(False)
    # The plugin supplies the model classes; trust_remote_code=False refuses the repo's code.
    transformers_plugin.register()
    import transformer_lens

    print(
        f"torch={torch.__version__} transformers={transformers.__version__} "
        f"transformer_lens={Path(transformer_lens.__file__).parent}"
    )
    results = [check_revision(name, sha) for name, sha in REVISIONS.items()]
    print(
        "\n| revision | layers torch.equal | max logit diff vs HF (default / compat) "
        "| logits = opaque layout | hooked = NeuroCarto |"
    )
    print("|---|---|---|---|---|")
    for r in results:
        n_equal = sum(
            r.layers_equal_hf_input[i] and r.layers_equal_bridge_input[i]
            for i in r.recurrent_layers
        )
        hooked = (
            "all equal"
            if all(r.hooked_equal.values())
            else (
                ", ".join(f"{q} {d:.1e}" for q, d in r.hooked_diff.items() if not r.hooked_equal[q])
            )
        )
        print(
            f"| {r.name} | {n_equal}/{len(r.recurrent_layers)} | "
            f"{r.logit_diff:.3e} / {r.compat_logit_diff:.3e} | "
            f"{r.logits_equal_opaque} | {hooked} |"
        )


if __name__ == "__main__":
    main()
