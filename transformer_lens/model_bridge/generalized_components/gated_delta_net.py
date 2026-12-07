"""GatedDeltaNet bridges for Qwen3.5/Qwen3Next and separate-projection linear attention.

Reimplements forward to expose mech-interp-relevant intermediate states. A
prefill into an empty cache runs hooked and writes the conv and recurrent states
back; once the cache holds a layer's state (decode steps), that layer falls back
to HF's native forward.
"""
import inspect
import sys
from typing import Any, Dict, NamedTuple, Optional

import torch
import torch.nn.functional as F

from transformer_lens.ActivationCache import ActivationCache
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.ssm_protocol import (
    SSMStateHookMixin,
)

_MISSING = object()


class RecallWeights(NamedTuple):
    """Exact per-source decomposition of a gated delta rule layer's output.

    ``weights[b, h, t, s]`` is how much of ``v_s`` the target ``t`` reads, so
    ``o_t = sum_s weights[b, h, t, s] * v_s`` for every head. All tensors are float64.

    Attributes:
        weights: ``[batch, n_v_heads, target, source]``, zero above the diagonal.
        query: The cached query after the kernel's normalization, recomputed in
            float64: L2-normalized and scaled by ``1/sqrt(head_k_dim)``,
            ``[batch, seq, n_v_heads, head_k_dim]``.
        key: The cached key after the kernel's L2 normalization, recomputed in
            float64, ``[batch, seq, n_v_heads, head_k_dim]``.

    The normalization uses the kernel's formula, epsilon (1e-6) and scale, but
    as ``x / sqrt(sum(x^2) + eps)`` in float64, where the kernel computes
    ``x * rsqrt(sum(x^2) + eps)`` in float32. The two agree to fp32 rounding,
    not bit for bit.
    """

    weights: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor


def _resolve_hf_fn(hf: torch.nn.Module, instance_attr: str, module_attr: str) -> Any:
    """Resolve the function HF's GatedDeltaNet forward calls.

    transformers < 5.15 stores it on the instance; >= 5.15 calls a module-level
    function of the modeling file, which dispatches to the hub kernel when installed.
    """
    if hasattr(hf, instance_attr):
        return getattr(hf, instance_attr)
    fn = getattr(sys.modules[type(hf).__module__], module_attr, _MISSING)
    if fn is _MISSING:
        raise AttributeError(
            f"{type(hf).__name__} has neither a `{instance_attr}` attribute "
            f"(transformers < 5.15) nor a module-level `{module_attr}` in "
            f"{type(hf).__module__} (transformers >= 5.15); GatedDeltaNetBridge "
            "supports transformers >= 5.9 and was tested up to 5.23."
        )
    return fn


def _cache_from_kwargs(kwargs: Dict[str, Any]) -> Any:
    """The HF cache: ``cache`` on transformers >= 5.24, ``cache_params`` before."""
    cache = kwargs.get("cache")
    return cache if cache is not None else kwargs.get("cache_params")


def _write_prefill_conv_state(
    cache: Any, mixed_qkv: torch.Tensor, layer_idx: int, conv_kernel_size: int
) -> torch.Tensor:
    """Store a prefill's conv state in a linear-attention ``DynamicCache``.

    Returns the conv input HF uses: transformers >= 5.15 has the cache left-pad
    short prefills and return the padded tensor; earlier versions store a padded
    copy and convolve the raw input.
    """
    layer_update = type(cache.layers[layer_idx]).update_conv_state
    if "conv_kernel_size" in inspect.signature(layer_update).parameters:
        return cache.update_conv_state(mixed_qkv, layer_idx, conv_kernel_size=conv_kernel_size)
    padded = F.pad(mixed_qkv, (conv_kernel_size - mixed_qkv.shape[-1], 0))
    cache.update_conv_state(padded, layer_idx)
    return mixed_qkv


class GatedDeltaNetBridge(SSMStateHookMixin, GeneralizedComponent):
    """Bridge for GatedDeltaNet linear-attention with full hook decomposition.

    Hooks (prefill, in execution order):
        hook_in: input hidden_states [batch, seq, d_model]
        hook_q_pre_conv: Q after projection, before conv [batch, seq, n_k_heads, head_k_dim]
        hook_k_pre_conv: K after projection, before conv [batch, seq, n_k_heads, head_k_dim]
        hook_v_pre_conv: V after projection, before conv [batch, seq, n_v_heads, head_v_dim]
        hook_q: Q after conv, pre-GQA-expansion [batch, seq, n_k_heads, head_k_dim]
            Note: on standard attn layers, hook_q is post-projection. Here it's
            post-conv — use hook_q_pre_conv for the projection-only output.
        hook_k: K after conv [batch, seq, n_k_heads, head_k_dim]
        hook_v: V after conv [batch, seq, n_v_heads, head_v_dim]
        hook_beta_logit: pre-sigmoid write gate logit, per v-head [batch, seq, n_v_heads]
        hook_beta: write strength the kernel consumes, per v-head [batch, seq, n_v_heads]:
            sigmoid(b), times 2 in the separate-projection family when allow_neg_eigval is set
        hook_log_decay: log-space decay g (NEGATIVE; multiplicative decay = exp(g)),
            per v-head [batch, seq, n_v_heads]
        hook_recurrence_out: output of linear recurrence [batch, seq, n_v_heads, head_v_dim]
        hook_gate_input: z tensor (pre-silu) for GatedRMSNorm [batch, seq, n_v_heads, head_v_dim]
        hook_ssm_state: recurrent state trajectory S_t [batch, seq, n_v_heads, head_k_dim,
            head_v_dim] — fires ONLY on the opt-in eager-scan path (eager_scan=True),
            which swaps the fused kernel for a Python delta-rule scan so S_t can be
            read/patched. hook_ssm_write (alias -> hook_beta) is the write strength and
            propagates through the scan.
        hook_out: final output to residual stream [batch, seq, d_model]

    Once the cache (passed as ``cache``, or ``cache_params`` before transformers
    5.24) holds this layer's state, i.e. on decode steps, only hook_in/hook_out
    fire. A prefill into an empty cache runs hooked and writes the states back.

    Property aliases:
        W_in_proj_qkvz, W_in_proj_ba, W_out_proj, A_log, dt_bias
    """

    hook_aliases = {
        "hook_linear_attn_in": "hook_in",
        "hook_linear_attn_out": "hook_out",
        # Canonical SSM vocabulary (additive) — maps onto GDN's existing hooks so
        # interp tools can find these quantities by the same name across families.
        # Semantic mapping: q reads the state (~C), k writes to it (~B), the gate
        # g is the decay, beta is the per-step write strength.
        "hook_ssm_out": "hook_out",
        "hook_ssm_C": "hook_q",
        "hook_ssm_B": "hook_k",
        "hook_ssm_decay": "hook_log_decay",
        "hook_ssm_write": "hook_beta",
    }

    property_aliases = {
        "W_in_proj_qkvz": "in_proj_qkvz.weight",
        "W_in_proj_ba": "in_proj_ba.weight",
        "W_out_proj": "out_proj.weight",
        "A_log": "A_log",
        "dt_bias": "dt_bias",
    }

    def __init__(
        self,
        name: str,
        config: Optional[Any] = None,
        submodules: Optional[Dict[str, GeneralizedComponent]] = None,
        **kwargs,
    ):
        super().__init__(name, config=config, submodules=submodules or {}, **kwargs)
        # Pre-conv (after projection split, before causal conv mixes positions)
        self.hook_q_pre_conv = HookPoint()
        self.hook_k_pre_conv = HookPoint()
        self.hook_v_pre_conv = HookPoint()
        # Post-conv (pre-GQA-expansion, pre-recurrence)
        self.hook_q = HookPoint()
        self.hook_k = HookPoint()
        self.hook_v = HookPoint()
        # Gate parameters (per v-head)
        self.hook_beta_logit = HookPoint()
        self.hook_beta = HookPoint()
        self.hook_log_decay = HookPoint()
        # Recurrence output + gated norm input
        self.hook_recurrence_out = HookPoint()
        self.hook_gate_input = HookPoint()
        # hook_ssm_state + eager_scan come from SSMStateHookMixin; hook_ssm_write is
        # an alias onto hook_beta (the delta rule's write is state-dependent).

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if self.original_component is None:
            raise RuntimeError(f"Original component not set for {self.name}.")

        # Dispatch on whether the cache holds state, not on whether one was passed:
        # a prefill into an empty cache runs hooked and writes the states back.
        cache = _cache_from_kwargs(kwargs)
        if cache is not None and self._cache_holds_state(cache):
            return self._native_forward(*args, **kwargs)
        return self._hooked_forward(*args, **kwargs)

    def _native_forward(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate to HF with hook_in/hook_out only (decode from cached state)."""
        assert self.original_component is not None
        if "hidden_states" in kwargs:
            kwargs["hidden_states"] = self.hook_in(kwargs["hidden_states"])
        elif len(args) > 0 and isinstance(args[0], torch.Tensor):
            args = (self.hook_in(args[0]),) + args[1:]

        output = self.original_component(*args, **kwargs)

        if isinstance(output, tuple) and len(output) > 0:
            first = output[0]
            if isinstance(first, torch.Tensor):
                return (self.hook_out(first),) + output[1:]
            return output
        if isinstance(output, torch.Tensor):
            return self.hook_out(output)
        return output

    def _hooked_forward(self, *args: Any, **kwargs: Any) -> Any:
        """Reimplemented forward exposing all intermediate states (prefill)."""
        hf: Any = self.original_component

        if "hidden_states" in kwargs:
            hidden_states = kwargs["hidden_states"]
        elif len(args) > 0 and isinstance(args[0], torch.Tensor):
            hidden_states = args[0]
        else:
            raise ValueError("Could not find hidden_states")
        cache = _cache_from_kwargs(kwargs)

        attention_mask = kwargs.get("attention_mask")
        if attention_mask is not None:
            # HF's own helper: transformers < 5.15 leaves batch-1 inputs unmasked.
            apply_mask = getattr(
                sys.modules[type(hf).__module__], "apply_mask_to_padding_states", None
            )
            if apply_mask is not None:
                hidden_states = apply_mask(hidden_states, attention_mask)
            else:
                hidden_states = hidden_states * attention_mask.unsqueeze(-1)

        hidden_states = self.hook_in(hidden_states)
        query, key, value, z, b, a = self._project(hf, hidden_states)

        # --- Pre-conv hooks (per-head shape, before conv mixes positions) ---
        query = self.hook_q_pre_conv(query)
        key = self.hook_k_pre_conv(key)
        value = self.hook_v_pre_conv(value)

        query, key, value = self._short_conv(hf, query, key, value, cache)

        # --- Post-conv hooks (pre-GQA-expansion, pre-recurrence) ---
        query = self.hook_q(query)
        key = self.hook_k(key)
        value = self.hook_v(value)

        # --- Gate parameters (per v-head) ---
        b = self.hook_beta_logit(b)
        beta = self.hook_beta(self._write_strength(hf, b))

        # g is log-space decay (NEGATIVE); multiplicative decay = exp(g)
        g = -hf.A_log.float().exp() * F.softplus(a.float() + hf.dt_bias)
        g = self.hook_log_decay(g)

        # GQA expansion (Q/K from n_k_heads → n_v_heads)
        if hf.num_v_heads // hf.num_k_heads > 1:
            repeat = hf.num_v_heads // hf.num_k_heads
            query = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)

        # --- Core linear recurrence ---
        # Default: HF's opaque fused kernel. eager_scan: a Python delta-rule scan
        # that fires hook_ssm_state so the state trajectory can be intervened on.
        if self.eager_scan:
            state_traj, core_out = self._gated_delta_scan(
                query, key, value, g, beta, fire_hook=True
            )
            core_out = core_out.to(value.dtype)
            # Clone so the cache does not keep the whole trajectory alive.
            final_state = state_traj[:, -1].clone()
        else:
            chunk_gated_delta_rule = _resolve_hf_fn(
                hf, "chunk_gated_delta_rule", "torch_chunk_gated_delta_rule"
            )
            core_out, final_state = chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
            )
        if cache is not None:
            self._store_recurrent_state(hf, cache, final_state)
        core_out = self.hook_recurrence_out(core_out)

        z = self.hook_gate_input(z)
        output = self._output(hf, core_out, z)
        return self.hook_out(output)

    def _project(self, hf: Any, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Input projections as per-head ``(query, key, value, z, b, a)``.

        query/key ``[batch, seq, n_k_heads, head_k_dim]``, value/z ``[batch, seq,
        n_v_heads, head_v_dim]``, b/a ``[batch, seq, n_v_heads]``.
        """
        batch_size, seq_len, _ = hidden_states.shape
        if hasattr(hf, "in_proj_qkvz"):
            # Qwen3Next: fused Q+K+V+Z projection, fused beta+alpha
            projected_qkvz = hf.in_proj_qkvz(hidden_states)
            projected_ba = hf.in_proj_ba(hidden_states)
            return tuple(hf.fix_query_key_value_ordering(projected_qkvz, projected_ba))
        # Qwen3.5: separate projections (in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)
        mixed_qkv_flat = hf.in_proj_qkv(hidden_states)
        z = hf.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, hf.head_v_dim)
        b = hf.in_proj_b(hidden_states)
        a = hf.in_proj_a(hidden_states)
        q_flat, k_flat, v_flat = torch.split(
            mixed_qkv_flat, [hf.key_dim, hf.key_dim, hf.value_dim], dim=-1
        )
        query = q_flat.reshape(batch_size, seq_len, -1, hf.head_k_dim)
        key = k_flat.reshape(batch_size, seq_len, -1, hf.head_k_dim)
        value = v_flat.reshape(batch_size, seq_len, -1, hf.head_v_dim)
        return query, key, value, z, b, a

    def _short_conv(
        self,
        hf: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cache: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal short convolution over Q/K/V; writes the conv state to ``cache``.

        One depthwise ``hf.conv1d`` over the concatenated channels. Inputs and
        outputs are per-head.
        """
        batch_size, seq_len = query.shape[:2]
        mixed_qkv = torch.cat(
            [x.reshape(batch_size, seq_len, -1) for x in (query, key, value)], dim=-1
        ).transpose(1, 2)
        if cache is not None:
            mixed_qkv = _write_prefill_conv_state(
                cache, mixed_qkv, hf.layer_idx, hf.conv_kernel_size
            )
        # None only on transformers < 5.15 without the causal-conv1d kernel.
        # Positional: the >= 5.15 signature takes no x=/seq_idx=.
        causal_conv1d_fn = _resolve_hf_fn(hf, "causal_conv1d_fn", "causal_conv1d_fn")
        if causal_conv1d_fn is not None:
            mixed_qkv = causal_conv1d_fn(
                mixed_qkv,
                hf.conv1d.weight.squeeze(1),
                hf.conv1d.bias,
                activation=hf.activation,
            )
        else:
            mixed_qkv = F.silu(hf.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])
        # The >= 5.15 cache left-pads short prefills; HF keeps the last seq_len steps.
        mixed_qkv = mixed_qkv[:, :, -seq_len:].transpose(1, 2)

        query, key, value = torch.split(mixed_qkv, [hf.key_dim, hf.key_dim, hf.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, hf.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, hf.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, hf.head_v_dim)
        return query, key, value

    def _write_strength(self, hf: Any, b: torch.Tensor) -> torch.Tensor:
        """Write strength the kernel consumes, from the pre-sigmoid logit."""
        return b.sigmoid()

    def _output(self, hf: Any, core_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Gated RMSNorm ``norm(core_out) * silu(z)``, then the output projection."""
        batch_size, seq_len = core_out.shape[:2]
        normed = hf.norm(core_out.reshape(-1, core_out.shape[-1]), z.reshape(-1, z.shape[-1]))
        return hf.out_proj(normed.reshape(z.shape).reshape(batch_size, seq_len, -1))

    def _cache_holds_state(self, cache: Any) -> bool:
        """True once this layer's conv/recurrent state is in ``cache`` (decode)."""
        assert self.original_component is not None
        return bool(cache.has_previous_state(self.original_component.layer_idx))

    def _store_recurrent_state(self, hf: Any, cache: Any, state: torch.Tensor) -> None:
        """Write the prefill's final recurrent state to ``cache``."""
        cache.update_recurrent_state(state, hf.layer_idx)

    @staticmethod
    def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Match the kernel's internal Q/K L2 normalization (use_qk_l2norm_in_kernel)."""
        return x / torch.sqrt((x * x).sum(-1, keepdim=True) + eps)

    def _gated_delta_scan(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        fire_hook: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eager gated-delta-rule recurrence — the readable form of the fused kernel.

        Reproduces HF ``torch_recurrent_gated_delta_rule``: L2-normalize Q/K, scale
        Q by ``1/sqrt(head_k_dim)``, then per step::

            S_t = exp(g_t) · S_{t-1}                          (decay)
            delta_t = (v_t - S_t^T k_t) · beta_t              (delta rule: remove then write)
            S_t = S_t + k_t ⊗ delta_t                         -> hook_ssm_state trajectory
            o_t = S_t^T q_t

        Q/K are assumed already GQA-expanded to ``n_v_heads``. Matches the fused
        kernel only to fp tolerance (≈1e-6 fp32), never bit-for-bit; O(seq) Python.

        Args:
            query, key: ``[batch, seq, n_v_heads, head_k_dim]`` (post-conv, pre-norm).
            value: ``[batch, seq, n_v_heads, head_v_dim]``.
            g: log-space decay ``[batch, seq, n_v_heads]`` (NEGATIVE; decay = exp(g)).
            beta: write strength ``[batch, seq, n_v_heads]``.
            fire_hook: if True, fire ``hook_ssm_state`` on the trajectory and
                recompute ``o_t`` from the (possibly patched) state.

        Returns:
            ``(state_traj, core_out)`` — state ``[batch, seq, n_v_heads, head_k_dim,
            head_v_dim]`` and output ``[batch, seq, n_v_heads, head_v_dim]``.
        """
        q = self._l2norm(query.float())
        k = self._l2norm(key.float())
        v = value.float()
        q = q * (q.shape[-1] ** -0.5)
        g_f = g.float()
        beta_f = beta.float()

        batch, seq_len, n_v, k_dim = q.shape
        v_dim = v.shape[-1]
        state = torch.zeros(batch, n_v, k_dim, v_dim, dtype=q.dtype, device=q.device)
        states = []
        outs = []
        for t in range(seq_len):
            q_t, k_t, v_t = q[:, t], k[:, t], v[:, t]  # [batch, n_v, dim]
            decay = g_f[:, t].exp()[:, :, None, None]  # [batch, n_v, 1, 1]
            beta_t = beta_f[:, t][:, :, None]  # [batch, n_v, 1]
            state = state * decay
            kv_mem = (state * k_t[:, :, :, None]).sum(dim=-2)  # [batch, n_v, v_dim]
            delta = (v_t - kv_mem) * beta_t
            state = state + k_t[:, :, :, None] * delta[:, :, None, :]
            states.append(state)
            outs.append((state * q_t[:, :, :, None]).sum(dim=-2))

        state_traj = torch.stack(states, dim=1)  # [batch, seq, n_v, k_dim, v_dim]
        if fire_hook:
            state_traj = self.hook_ssm_state(state_traj)
            # Recompute o_t = S_t^T q_t from the (possibly patched) trajectory.
            core_out = torch.einsum("bshkv,bshk->bshv", state_traj, q)
        else:
            core_out = torch.stack(outs, dim=1)  # [batch, seq, n_v, v_dim]
        return state_traj, core_out

    def compute_ssm_state(
        self,
        cache: ActivationCache,
        layer_idx: int,
        time_step: Optional[int] = None,
    ) -> torch.Tensor:
        """Reconstruct the recurrent state ``S`` of the gated delta rule from cache.

        Read-only: replays the eager delta-rule scan (``_gated_delta_scan``) on the
        cached hook_q/k/v/beta/log_decay — no ``forward()`` re-run. Faithful (the
        full delta rule, key-removal included), unlike ``compute_effective_attention``
        which is a gated-linear-attention heuristic that drops key removal.

        Requires the interior hooks, which fire on the hooked prefill path
        (``run_with_cache(tokens)``) but not on decode steps from cached state.

        On padded batches the cached hooks are unmasked, so ``S`` is exact only at
        non-pad positions; pad-position state is out of contract.

        Args:
            cache: ActivationCache from ``run_with_cache(..., use_cache=False)``.
            layer_idx: Block index for this linear_attn layer.
            time_step: If given, return only ``S`` at that position
                (``[batch, n_v_heads, head_k_dim, head_v_dim]``). None returns
                every step.

        Returns:
            ``[batch, seq, n_v_heads, head_k_dim, head_v_dim]`` for all steps, or
            ``[batch, n_v_heads, head_k_dim, head_v_dim]`` for a single ``time_step``.

        Memory is O(batch · n_v_heads · seq · head_k_dim · head_v_dim); pass
        ``time_step`` (or short sequences) when that is too large.
        """
        prefix = f"blocks.{layer_idx}.linear_attn"
        q_key = f"{prefix}.hook_q"
        k_key = f"{prefix}.hook_k"
        v_key = f"{prefix}.hook_v"
        beta_key = f"{prefix}.hook_beta"
        decay_key = f"{prefix}.hook_log_decay"

        for key in (q_key, k_key, v_key, beta_key, decay_key):
            if key not in cache:
                raise RuntimeError(
                    f"compute_ssm_state needs {key!r} in cache. Run "
                    "run_with_cache(tokens, use_cache=False) on the bridge first."
                )

        q = cache[q_key].float()  # [batch, seq, n_k_heads, head_k_dim]
        k = cache[k_key].float()
        v = cache[v_key].float()  # [batch, seq, n_v_heads, head_v_dim]
        beta = cache[beta_key].float()  # [batch, seq, n_v_heads]
        g = cache[decay_key].float()  # [batch, seq, n_v_heads]

        # GQA expansion to n_v_heads (Q/K carry n_k_heads).
        n_v = v.shape[2]
        if q.shape[2] < n_v:
            repeat = n_v // q.shape[2]
            q = q.repeat_interleave(repeat, dim=2)
            k = k.repeat_interleave(repeat, dim=2)

        state_traj, _ = self._gated_delta_scan(q, k, v, g, beta, fire_hook=False)
        if time_step is not None:
            return state_traj[:, time_step]
        return state_traj

    def compute_effective_attention(
        self,
        cache: ActivationCache,
        layer_idx: int,
    ) -> torch.Tensor:
        """Materialize a heuristic effective-attention matrix from cached hooks.

        Uses the gated-linear-attention form of the recurrence (the exact gated
        *delta* rule additionally removes the key being written)::

            S_t ≈ exp(g_t) * S_{t-1} + beta_t * v_t @ k_t^T
            o_t = S_t^T @ q_t
            M[i,j] = (q_i^T @ k_j) * beta_j * prod_{t=j+1}^{i} exp(g_t)

        so ``M`` is an interpretability heuristic, not a faithful output decomposition.

        Requires the interior hooks (hook_q/k/beta/log_decay), which fire on the
        hooked prefill path (``run_with_cache(tokens)``). Decode steps from cached
        state expose only hook_in/hook_out and this method then raises.

        **Measured divergence (tiny random-init test fixture, seed-stable):**

        - *L2-norm gap.* The fused kernel L2-normalizes Q/K internally
          (``use_qk_l2norm_in_kernel=True``) but the hooked Q/K are pre-norm, so
          ``M`` differs from the normalized form by ≈1.0 relative when Q/K norms
          are small/non-uniform (the random-init regime); the gap shrinks toward 0
          as norms equalize after training.
        - *Delta-rule omission.* Even with normalized Q/K, ``M @ V`` reconstructs
          the fused-kernel ``hook_recurrence_out`` only to O(1) relative error
          because the key-removal term is dropped.

        Args:
            cache: ActivationCache from ``run_with_cache(..., use_cache=False)``.
            layer_idx: Block index for this linear_attn layer.

        Returns:
            ``[batch, n_v_heads, seq, seq]`` causal matrix (upper triangle zero).

        Cost is O(batch * n_heads * seq^2); use on short sequences.
        """
        prefix = f"blocks.{layer_idx}.linear_attn"
        q_key = f"{prefix}.hook_q"
        k_key = f"{prefix}.hook_k"
        beta_key = f"{prefix}.hook_beta"
        decay_key = f"{prefix}.hook_log_decay"

        for key in [q_key, k_key, beta_key, decay_key]:
            if key not in cache:
                raise RuntimeError(
                    f"compute_effective_attention needs {key!r} in cache. "
                    "Run run_with_cache() on the bridge first."
                )

        # [batch, seq, n_k_heads, head_k_dim] — pre-GQA-expansion
        q = cache[q_key].float()
        k = cache[k_key].float()
        beta = cache[beta_key].float()  # [batch, seq, n_v_heads]
        g = cache[decay_key].float()  # [batch, seq, n_v_heads]

        # GQA expansion to match n_v_heads
        if q.shape[2] < beta.shape[-1]:
            repeat = beta.shape[-1] // q.shape[2]
            q = q.repeat_interleave(repeat, dim=2)
            k = k.repeat_interleave(repeat, dim=2)

        batch, seq, n_heads, d_head = q.shape

        # QK similarity: [batch, n_heads, seq_i, seq_j]
        q_perm = q.permute(0, 2, 1, 3)
        k_perm = k.permute(0, 2, 1, 3)
        qk = torch.matmul(q_perm, k_perm.transpose(-2, -1))

        # Cumulative decay: L[i,j] = exp(sum g[j+1..i])
        g_perm = g.permute(0, 2, 1)  # [batch, n_heads, seq]
        cumsum_g = torch.cumsum(g_perm, dim=-1)
        L_log = cumsum_g[:, :, :, None] - cumsum_g[:, :, None, :]

        causal_mask = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=q.device))
        L = torch.where(causal_mask[None, None], torch.exp(L_log), torch.zeros_like(L_log))

        # M[i,j] = qk[i,j] * beta[j] * L[i,j]
        beta_col = beta.permute(0, 2, 1)[:, :, None, :]
        return qk * beta_col * L

    def compute_recall_weights(
        self,
        cache: ActivationCache,
        layer_idx: int,
    ) -> RecallWeights:
        """Exact recall weights of the gated delta rule, erase term included.

        Unlike ``compute_effective_attention``, the weights reproduce the
        recurrence output: ``o_t = sum_s W[t, s] v_s``. Unrolling
        ``S_t = exp(g_t) (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T``
        backward from ``o_t = S_t^T q_t`` gives, with ``r = q_t`` at ``s = t``::

            W[t, s] = beta_s (k_s . r)
            r      <- exp(g_s) (r - W[t, s] k_s)      then s <- s - 1

        Query and key are normalized and scaled with the same formula, epsilon
        and scale as ``compute_ssm_state``, recomputed in float64, and returned
        so callers can store them. They match what the fp32 kernel read to fp32
        rounding (see :class:`RecallWeights`). Computed in float64 from the
        cached hooks; no ``forward()`` re-run.

        Requires the interior hooks, which fire on the hooked prefill path
        (``run_with_cache(tokens)``) but not on decode steps from cached state.

        Args:
            cache: ActivationCache from ``run_with_cache`` on the bridge.
            layer_idx: Block index for this linear_attn layer.

        Returns:
            :class:`RecallWeights` with ``weights`` ``[batch, n_v_heads, target,
            source]`` and the query and key ``[batch, seq, n_v_heads, head_k_dim]``.

        Cost is O(batch * n_v_heads * seq^2 * head_k_dim) over a Python loop of
        ``seq`` steps; use on short sequences. ``weights`` alone takes
        ``8 * batch * n_v_heads * seq^2`` bytes (float64), e.g. 512 MiB at
        batch 1, 16 value heads and 2048 tokens. The loop adds a few
        ``[batch, n_v_heads, seq, head_k_dim]`` float64 temporaries.
        """
        prefix = f"blocks.{layer_idx}.linear_attn"
        q_key = f"{prefix}.hook_q"
        k_key = f"{prefix}.hook_k"
        beta_key = f"{prefix}.hook_beta"
        decay_key = f"{prefix}.hook_log_decay"

        for hook_name in (q_key, k_key, beta_key, decay_key):
            if hook_name not in cache:
                raise RuntimeError(
                    f"compute_recall_weights needs {hook_name!r} in cache. "
                    "Run run_with_cache() on the bridge first."
                )

        query = cache[q_key].double()  # [batch, seq, n_k_heads, head_k_dim]
        key = cache[k_key].double()
        beta = cache[beta_key].double()  # [batch, seq, n_v_heads]
        g = cache[decay_key].double()  # [batch, seq, n_v_heads]

        # GQA expansion to n_v_heads, as in the hooked forward.
        n_v = beta.shape[-1]
        if query.shape[2] < n_v:
            repeat = n_v // query.shape[2]
            query = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)
        query = self._l2norm(query) * (query.shape[-1] ** -0.5)
        key = self._l2norm(key)

        batch, seq_len, n_heads, _ = query.shape
        keys = key.transpose(1, 2)  # [batch, n_v, source, k_dim]
        betas = beta.transpose(1, 2)  # [batch, n_v, source]
        decays = g.transpose(1, 2).exp()
        # What each target's query still reads, unrolled back to the current source.
        read = query.transpose(1, 2).clone()  # [batch, n_v, target, k_dim]
        weights = query.new_zeros(batch, n_heads, seq_len, seq_len)
        targets = torch.arange(seq_len, device=query.device)
        for source in range(seq_len - 1, -1, -1):
            k_s = keys[:, :, source, None, :]  # [batch, n_v, 1, k_dim]
            weight = betas[:, :, source, None] * (read * k_s).sum(-1)  # [batch, n_v, target]
            active = targets >= source
            weights[:, :, :, source] = torch.where(active, weight, 0.0)
            erased = decays[:, :, source, None, None] * (read - weight[..., None] * k_s)
            read = torch.where(active[:, None], erased, read)
        return RecallWeights(weights=weights, query=query, key=key)


class SeparateProjectionGatedDeltaNetBridge(GatedDeltaNetBridge):
    """GatedDeltaNet with separate projections and per-stream short convolutions.

    The OLMo Hybrid layout: separate ``q_proj``/``k_proj``/``v_proj``/``a_proj``/
    ``b_proj``/``g_proj``, a short convolution per Q/K/V stream
    (``q_conv1d``/``k_conv1d``/``v_conv1d``), a write strength doubled when
    ``allow_neg_eigval`` is set, and ``o_norm``/``o_proj`` on the output. The
    convolutions and the output norm are the model's own submodules.

    transformers >= 5.15 fuses OLMo Hybrid's three convolutions into one
    ``conv1d`` over the concatenated streams; that layout takes the base
    class's fused convolution and cache handling.

    Hooks match :class:`GatedDeltaNetBridge`; ``hook_beta`` holds the doubled
    write strength when ``allow_neg_eigval`` is set.

    Property aliases:
        W_q_proj, W_k_proj, W_v_proj, W_a_proj, W_b_proj, W_g_proj, W_o_proj,
        A_log, dt_bias
    """

    property_aliases = {
        "W_q_proj": "q_proj.weight",
        "W_k_proj": "k_proj.weight",
        "W_v_proj": "v_proj.weight",
        "W_a_proj": "a_proj.weight",
        "W_b_proj": "b_proj.weight",
        "W_g_proj": "g_proj.weight",
        "W_o_proj": "o_proj.weight",
        "A_log": "A_log",
        "dt_bias": "dt_bias",
    }

    def _project(self, hf: Any, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        batch_size, seq_len, _ = hidden_states.shape
        query = hf.q_proj(hidden_states).reshape(batch_size, seq_len, -1, hf.head_k_dim)
        key = hf.k_proj(hidden_states).reshape(batch_size, seq_len, -1, hf.head_k_dim)
        value = hf.v_proj(hidden_states).reshape(batch_size, seq_len, -1, hf.head_v_dim)
        z = hf.g_proj(hidden_states).reshape(batch_size, seq_len, -1, hf.head_v_dim)
        return query, key, value, z, hf.b_proj(hidden_states), hf.a_proj(hidden_states)

    def _short_conv(
        self,
        hf: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cache: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not hasattr(hf, "q_conv1d"):
            return super()._short_conv(hf, query, key, value, cache)
        batch_size, seq_len = query.shape[:2]
        outputs = []
        conv_states = []
        for stream, conv in ((query, hf.q_conv1d), (key, hf.k_conv1d), (value, hf.v_conv1d)):
            # Hooked only before this layer has state, so there is no conv context.
            out, conv_state = conv(
                stream.reshape(batch_size, seq_len, -1),
                cache=None,
                use_precomputed=False,
                output_final_state=cache is not None,
            )
            outputs.append(out.reshape(stream.shape))
            conv_states.append(conv_state)
        if cache is not None:
            cache.conv_states_q[hf.layer_idx] = conv_states[0]
            cache.conv_states_k[hf.layer_idx] = conv_states[1]
            cache.conv_states_v[hf.layer_idx] = conv_states[2]
        return outputs[0], outputs[1], outputs[2]

    def _write_strength(self, hf: Any, b: torch.Tensor) -> torch.Tensor:
        beta = b.sigmoid()
        if hf.allow_neg_eigval:
            beta = beta * 2.0
        return beta

    def _output(self, hf: Any, core_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = core_out.shape[:2]
        normed = hf.o_norm(core_out.reshape(-1, hf.head_v_dim), z.reshape(-1, hf.head_v_dim))
        return hf.o_proj(normed.reshape(batch_size, seq_len, -1))

    def _cache_holds_state(self, cache: Any) -> bool:
        # The split layout's own cache keeps per-layer q/k/v conv states.
        split_conv_states = getattr(cache, "conv_states_q", None)
        if split_conv_states is None:
            return super()._cache_holds_state(cache)
        assert self.original_component is not None
        return split_conv_states[self.original_component.layer_idx] is not None

    def _store_recurrent_state(self, hf: Any, cache: Any, state: torch.Tensor) -> None:
        if getattr(cache, "conv_states_q", None) is None:
            super()._store_recurrent_state(hf, cache, state)
            return
        cache.recurrent_states[hf.layer_idx] = state
