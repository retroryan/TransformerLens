"""Olmicro architecture adapter.

AllenAI's Olmicro (``OlmicroForCausalLM``, olmicro-275m-base) is a hybrid of
GatedDeltaNet linear-attention layers and full-attention layers, listed per
layer in ``config.layer_types``. Both layer kinds are peri-norm: each sub-block
computes ``residual + post_norm(mixer(pre_norm(x)))``. The embedding is scaled
by ``config.embed_scale`` and then normalized by ``model.embed_norm``. There is
no positional encoding, and the unembedding is untied.

Full-attention layers reimplement attention so the pattern hooks fire. They
have per-head QK norms and an elementwise sigmoid output gate,
``sigmoid(attn_gate(x))``, applied before ``o_proj``. ``hook_z`` fires before
the gate, so it equals the pattern times the values. ``hook_gate`` holds the
gate logits before the sigmoid. ``o.hook_in`` holds the gated values that
enter ``o_proj``.

Linear-attention layers run through ``OlmicroGatedDeltaNetBridge``, a member
of the split-convolution Gated DeltaNet family, which exposes the recurrence's
interior hooks. It refuses a layer that runs any part on flash-linear-attention.
Generation uses the model's own ``OlmicroDynamicCache``.
"""

import sys
from typing import Any

import torch
import torch.nn as nn

from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    BlockBridge,
    EmbeddingBridge,
    LinearBridge,
    PositionEmbeddingsAttentionBridge,
    RMSNormalizationBridge,
    SeparateProjectionGatedDeltaNetBridge,
    UnembeddingBridge,
)
from transformer_lens.model_bridge.generalized_components.gated_delta_net import (
    _resolve_hf_fn,
)


class OlmicroAttentionBridge(PositionEmbeddingsAttentionBridge):
    """Gated NoPE attention whose ``hook_z`` fires before the output gate.

    The base class aliases ``hook_z`` to ``o.hook_in``, which on Olmicro holds
    the gated values. This bridge owns ``hook_z`` instead and fires it on the
    pattern-weighted values, so ``z`` equals the pattern times the values.
    """

    hook_aliases = {
        alias: target for alias, target in AttentionBridge.hook_aliases.items() if alias != "hook_z"
    }
    rope_optional = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.hook_z = HookPoint()

    def _setup_qkv_hook_reshaping(self) -> None:
        """Give the owned ``hook_z`` the same head split as ``o.hook_in``."""
        super()._setup_qkv_hook_reshaping()
        o_module = getattr(self, "o", None)
        if o_module is not None and hasattr(o_module, "hook_in"):
            self.hook_z.hook_conversion = o_module.hook_in.hook_conversion

    def _pre_gate_output(self, attn_output: torch.Tensor) -> torch.Tensor:
        """Fire ``hook_z`` on the pattern-weighted values, before the gate."""
        return self.hook_z(attn_output)


class OlmicroGatedDeltaNetBridge(SeparateProjectionGatedDeltaNetBridge):
    """Olmicro's GatedDeltaNet layer on the split-convolution family.

    The plugin swaps four parts for flash-linear-attention's versions when that
    library is installed: the full-sequence kernel, the single-token kernel, the
    q/k/v short convolutions, and the gated output norm. Binding a layer raises
    RuntimeError unless all four are the modeling module's own PyTorch versions.

    The hooked pass calls the full-sequence kernel, the convolutions and the
    norm. It never calls the single-token kernel: only a decode step from a
    filled cache does, inside the plugin's own forward, which the bridge hands
    the whole layer to. That kernel is refused anyway. FLA swaps all four parts
    together, so a fast single-token kernel almost always means the library is
    installed, and a decode step through it would leave the PyTorch path.
    """

    def set_original_component(self, original_component: nn.Module) -> None:
        _require_torch_path(original_component)
        super().set_original_component(original_component)


def _require_torch_path(gated_delta_net: nn.Module) -> None:
    """Raise RuntimeError unless every swappable part is the PyTorch version.

    The layer must be an ``OlmicroGatedDeltaNet``. The kernels are compared by
    identity with the modeling module's ``torch_*_gated_delta_rule`` functions,
    and the convolutions and output norm by exact class. The error names every
    part that differs, with what was found and what was expected.
    """
    layer_class = type(gated_delta_net)
    if layer_class.__name__ != "OlmicroGatedDeltaNet":
        raise RuntimeError(
            f"Olmicro recurrent layer is a {layer_class.__name__}, not an "
            "OlmicroGatedDeltaNet, so its PyTorch path is unknown."
        )
    modeling = sys.modules[layer_class.__module__]
    convolution = getattr(modeling, "OlmicroShortConvolution", None)
    parts: list[tuple[str, Any, Any]] = [
        (
            "chunk_gated_delta_rule",
            _resolve_hf_fn(
                gated_delta_net, "chunk_gated_delta_rule", "torch_chunk_gated_delta_rule"
            ),
            getattr(modeling, "torch_chunk_gated_delta_rule", None),
        ),
        (
            "recurrent_gated_delta_rule",
            _resolve_hf_fn(
                gated_delta_net,
                "recurrent_gated_delta_rule",
                "torch_recurrent_gated_delta_rule",
            ),
            getattr(modeling, "torch_recurrent_gated_delta_rule", None),
        ),
        *(
            (name, type(getattr(gated_delta_net, name)), convolution)
            for name in ("q_conv1d", "k_conv1d", "v_conv1d")
        ),
        (
            "o_norm",
            type(gated_delta_net.o_norm),
            getattr(modeling, "OlmicroRMSNormGated", None),
        ),
    ]
    mismatches = [
        f"  {name}: found {_describe(found)}, expected {_describe(expected)}"
        + (
            " (a different object with the same name)"
            if _describe(found) == _describe(expected)
            else ""
        )
        for name, found, expected in parts
        if found is not expected
    ]
    if mismatches:
        raise RuntimeError(
            f"Olmicro recurrent layer {gated_delta_net.layer_idx} is not on the plugin's "
            "PyTorch path:\n"
            + "\n".join(mismatches)
            + "\nThe likely cause is flash-linear-attention: when it is installed, the "
            "plugin swaps these parts in at import. If it is not installed, something "
            "replaced or wrapped them after the modeling module loaded."
        )


def _describe(obj: Any) -> str:
    """Name a function or class by module and qualified name, else by repr."""
    qualname = getattr(obj, "__qualname__", None)
    if qualname is None:
        return repr(obj)
    return f"{getattr(obj, '__module__', '?')}.{qualname}"


class OlmicroArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for OlmicroForCausalLM models."""

    # Peri-norm sub-blocks and the linear-attention state are not fold-safe.
    supports_fold_ln = False

    def __init__(self, cfg: Any) -> None:
        """Initialize the Olmicro architecture adapter."""
        super().__init__(cfg)

        self._set_rms_rotary_defaults()
        # Olmicro has no positional encoding on any layer.
        self.cfg.positional_embedding_type = "none"
        self.cfg.attn_implementation = "eager"
        self.cfg.is_stateful = True
        # The tokenizer defines no BOS token.
        self.cfg.default_prepend_bos = False
        n_kv_heads = getattr(cfg, "num_key_value_heads", None) or getattr(
            cfg, "n_key_value_heads", None
        )
        if n_kv_heads is not None:
            self.cfg.n_key_value_heads = n_kv_heads
        # Per-layer mixer kinds, as on the other hybrid adapters.
        setattr(self.cfg, "layers_block_type", self._canonical_layer_types(cfg))

        self.weight_processing_conversions = {
            **self._qkvo_weight_conversions(),
        }

        self.component_mapping = {
            "embed": EmbeddingBridge(name="model.embed_tokens"),
            # HF scales the embedding by embed_scale before this norm.
            "embed_ln": RMSNormalizationBridge(name="model.embed_norm", config=self.cfg),
            "blocks": BlockBridge(
                name="model.layers",
                submodules={
                    "ln1": RMSNormalizationBridge(name="input_layernorm", config=self.cfg),
                    "ln1_post": RMSNormalizationBridge(
                        name="post_attention_layernorm", config=self.cfg
                    ),
                    "ln2": RMSNormalizationBridge(name="ffn_layernorm", config=self.cfg),
                    "ln2_post": RMSNormalizationBridge(
                        name="post_feedforward_layernorm", config=self.cfg
                    ),
                    "attn": OlmicroAttentionBridge(
                        name="self_attn",
                        config=self.cfg,
                        submodules={
                            "q": LinearBridge(name="q_proj"),
                            "k": LinearBridge(name="k_proj"),
                            "v": LinearBridge(name="v_proj"),
                            "o": LinearBridge(name="o_proj"),
                            "q_norm": RMSNormalizationBridge(name="q_norm", config=self.cfg),
                            "k_norm": RMSNormalizationBridge(name="k_norm", config=self.cfg),
                            "gate": LinearBridge(name="attn_gate"),
                        },
                        optional=True,
                    ),
                    "linear_attn": OlmicroGatedDeltaNetBridge(
                        name="linear_attn", config=self.cfg, optional=True
                    ),
                    "mlp": self._gated_mlp(),
                },
            ),
            "ln_final": RMSNormalizationBridge(name="model.norm", config=self.cfg),
            "unembed": UnembeddingBridge(name="lm_head", config=self.cfg),
        }

    def create_stateful_cache(
        self,
        hf_model: Any,
        batch_size: int,
        device: Any,
        dtype: Any,
    ) -> Any:
        """Olmicro keeps per-layer q/k/v conv states in its own cache class.

        The modeling code ships outside transformers (a plugin or remote
        code), so the cache class comes from the loaded model's own module.
        """
        modeling = sys.modules[type(hf_model.model).__module__]
        return modeling.OlmicroDynamicCache(config=hf_model.config)
