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

Linear-attention layers are delegated to HF as one opaque component, with
input and output hooks only. Generation uses the model's own
``OlmicroDynamicCache``.
"""

import sys
from typing import Any

import torch

from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    BlockBridge,
    EmbeddingBridge,
    LinearBridge,
    PositionEmbeddingsAttentionBridge,
    RMSNormalizationBridge,
    UnembeddingBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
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
                    "linear_attn": GeneralizedComponent(name="linear_attn", optional=True),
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
