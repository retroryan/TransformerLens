"""Writes through the inner hooks of SeparateProjectionGatedDeltaNetBridge.

Every write must take effect. A canary per writable hook makes a write that
changes a direction, not only a scale, and checks that the logits move. The
query and key hooks fire before the kernel's L2 norm, which would erase a pure
rescale. A hook that returns what it received must leave the logits bitwise
unchanged. The ablation zeroes one head's write strength and checks the
recurrence output against a float64 unroll of the delta rule. Each test runs
on tiny OLMo Hybrid and tiny Olmicro models.

How a write here differs from one through NeuroCarto's local recurrent hooks
(Track A):

- ``hook_q`` and ``hook_k`` hold the convolved query and key before the
  kernel's L2 norm. The kernel reads ``x * rsqrt(|x|^2 + 1e-6)`` of the written
  value and scales the query by ``1/sqrt(head_k_dim)`` itself. A write's norm
  is discarded only while ``|x|^2`` is far above the 1e-6 epsilon; a write
  that shrinks it toward the epsilon also shrinks what the kernel reads.
  Track A's ``q`` is the L2-normalized query scaled by ``1/sqrt(d_k)`` and its
  ``k`` the L2-normalized key, and the kernel reads a write there as is.
- ``hook_q`` and ``hook_k`` fire before the GQA expansion, one entry per key
  head, so a write to one key head moves ``n_v_heads / n_k_heads`` value
  heads. Track A's query and key are already repeated per value head.
- Every bridge hook is writable. Track A's hooks are read-only and take a
  write only inside ``writable_recurrent_hooks``.
- The bridge's decay hook is ``hook_log_decay``; Track A's is ``hook_g``.
  Both hold the log decay. ``hook_beta`` means the same in both: the write
  strength the kernel uses, times 2 when ``allow_neg_eigval`` is set.
"""

from collections.abc import Callable

import pytest
import torch

from tests.integration.model_bridge.tiny_gdn_bridges import (
    BRIDGE_CASES,
    tiny_gdn_bridge,
)
from tests.integration.model_bridge.tiny_olmo_hybrid import (
    INNER_HOOKS,
    LINEAR_LAYERS,
    max_relative_error,
    prompt_tokens,
    scan_mode,
)
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.bridge import TransformerBridge

Hook = Callable[[torch.Tensor, HookPoint], torch.Tensor | None]

# Hooks that hold one scalar per v-head; a canary reweights them across heads.
PER_HEAD_HOOKS = {"hook_beta_logit", "hook_beta", "hook_log_decay"}
# A vector stays this close to its own direction at most after a canary write.
# A pure rescale would leave the cosine at 1.
MAX_COSINE_AFTER_WRITE = 0.99
# A write that takes effect moves the logits by more than fp32 noise.
FP32_RELATIVE_TOLERANCE = 1e-5
ABLATED_HEAD = 1
ABLATED_POSITION = 10
# The fp32 kernel against the float64 unroll, relative to the largest value.
ABLATION_RELATIVE_TOLERANCE = 1e-5


@pytest.fixture(scope="module", params=BRIDGE_CASES)
def bridge(request) -> TransformerBridge:
    return tiny_gdn_bridge(request.param)


@pytest.fixture(scope="module")
def tokens() -> torch.Tensor:
    return prompt_tokens()


def _logits(
    bridge: TransformerBridge, tokens: torch.Tensor, hooks: list[tuple[str, Hook]]
) -> torch.Tensor:
    with torch.no_grad():
        return bridge.run_with_hooks(tokens, fwd_hooks=hooks)


def _writable_hooks(eager_scan: bool) -> list[str]:
    hooks = ["hook_in", *INNER_HOOKS, "hook_out"]
    return [*hooks, "hook_ssm_state"] if eager_scan else hooks


def _direction_changing_write(name: str, activation: torch.Tensor) -> torch.Tensor:
    """Zero each position's largest head for per-head scalars; reverse vectors.

    Zeroing the largest of ``n`` heads bounds the cosine by ``sqrt((n - 1) / n)``
    whatever the values, and keeps write strength and decay in their valid ranges.
    """
    if name in PER_HEAD_HOOKS:
        largest = activation.abs().argmax(dim=-1, keepdim=True)
        return activation.scatter(-1, largest, 0.0)
    return activation.flip(-1)


def _pass_through(fired: list[str]) -> Hook:
    """A hook that records its name and returns the tensor it received."""

    def hook_fn(activation: torch.Tensor, hook: HookPoint) -> torch.Tensor:
        fired.append(hook.name)
        return activation

    return hook_fn


def _ssm_state_hooks() -> list[str]:
    return [f"blocks.{layer}.linear_attn.hook_ssm_state" for layer in LINEAR_LAYERS]


def _scan_probe(fired: list[str], eager_scan: bool) -> list[tuple[str, Hook]]:
    """On the eager scan, record each ``hook_ssm_state``, which fires there only.

    The fused kernel never reaches the hook, so no probe goes on it there.
    """

    def record(activation: torch.Tensor, hook: HookPoint) -> None:
        fired.append(hook.name)

    return [(name, record) for name in _ssm_state_hooks()] if eager_scan else []


CANARY_CASES = [
    pytest.param(name, eager_scan, id=f"{name}-{'eager' if eager_scan else 'kernel'}")
    for eager_scan in (False, True)
    for name in _writable_hooks(eager_scan)
]


@pytest.mark.parametrize("eager_scan", [False, True], ids=["kernel", "eager"])
def test_pass_through_hooks_leave_the_logits_bitwise_unchanged(
    bridge: TransformerBridge, tokens: torch.Tensor, eager_scan: bool
) -> None:
    names = [
        f"blocks.{layer}.linear_attn.{name}"
        for layer in LINEAR_LAYERS
        for name in _writable_hooks(eager_scan)
    ]
    fired: list[str] = []
    hooks: list[tuple[str, Hook]] = [(name, _pass_through(fired)) for name in names]
    scan_fires: list[str] = []
    with scan_mode(bridge, eager_scan):
        unhooked = _logits(bridge, tokens, [])
        hooked = _logits(bridge, tokens, hooks + _scan_probe(scan_fires, eager_scan))
    if eager_scan:
        assert scan_fires == _ssm_state_hooks()
    assert sorted(fired) == sorted(names)
    assert torch.equal(hooked, unhooked)


@pytest.mark.parametrize("name, eager_scan", CANARY_CASES)
def test_a_direction_changing_write_changes_the_logits(
    bridge: TransformerBridge, tokens: torch.Tensor, name: str, eager_scan: bool
) -> None:
    with scan_mode(bridge, eager_scan):
        unhooked = _logits(bridge, tokens, [])
        for layer in LINEAR_LAYERS:
            cosines: list[torch.Tensor] = []

            def write(activation: torch.Tensor, hook: HookPoint) -> torch.Tensor:
                written = _direction_changing_write(name, activation)
                cosines.append(torch.nn.functional.cosine_similarity(activation, written, dim=-1))
                return written

            scan_fires: list[str] = []
            hooks = [
                (f"blocks.{layer}.linear_attn.{name}", write),
                *_scan_probe(scan_fires, eager_scan),
            ]
            hooked = _logits(bridge, tokens, hooks)
            if eager_scan:
                assert scan_fires == _ssm_state_hooks(), (layer, name)
            assert len(cosines) == 1, (layer, name)
            assert cosines[0].max() < MAX_COSINE_AFTER_WRITE, (layer, name)
            assert max_relative_error(hooked, unhooked) > FP32_RELATIVE_TOLERANCE, (layer, name)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The kernel's query and key normalization."""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def _unrolled_recurrence(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """Run the delta rule position by position from a zero state.

    ``q`` and ``k`` are the normalized, scaled, GQA-expanded values the kernel
    reads, ``[pos, head, d_k]``; ``v`` is ``[pos, head, d_v]``; ``beta`` and
    ``g`` are ``[pos, head]``. Returns ``[pos, head, d_v]``.
    """
    n_pos, n_heads, d_k = k.shape
    identity = torch.eye(d_k, dtype=k.dtype)
    state = torch.zeros(n_heads, d_k, v.shape[-1], dtype=k.dtype)
    outputs = []
    for t in range(n_pos):
        b = beta[t][:, None, None]
        outer_kk = k[t][:, :, None] * k[t][:, None, :]
        outer_kv = k[t][:, :, None] * v[t][:, None, :]
        state = g[t].exp()[:, None, None] * ((identity - b * outer_kk) @ state)
        state = state + b * outer_kv
        outputs.append(torch.einsum("hkv,hk->hv", state, q[t]))
    return torch.stack(outputs)


def _ablate_beta(positions: slice | int) -> Hook:
    def ablate(activation: torch.Tensor, hook: HookPoint) -> torch.Tensor:
        ablated = activation.clone()
        ablated[:, positions, ABLATED_HEAD] = 0.0
        return ablated

    return ablate


@pytest.mark.parametrize("layer", LINEAR_LAYERS)
@pytest.mark.parametrize(
    "positions", [ABLATED_POSITION, slice(None)], ids=["one_position", "all_positions"]
)
def test_zeroing_a_head_write_strength_matches_the_hand_computation(
    bridge: TransformerBridge, tokens: torch.Tensor, layer: int, positions: slice | int
) -> None:
    prefix = f"blocks.{layer}.linear_attn"
    quantities = ["hook_q", "hook_k", "hook_v", "hook_beta", "hook_log_decay"]
    with torch.no_grad():
        clean_logits, cache = bridge.run_with_cache(
            tokens,
            names_filter=lambda n: n.startswith(prefix)
            and n.rsplit(".", 1)[-1] in quantities + ["hook_recurrence_out"],
        )
    clean = {name: cache[f"{prefix}.{name}"][0].double() for name in quantities}
    clean_out = cache[f"{prefix}.hook_recurrence_out"][0].double()
    hf_layer = bridge.blocks[layer].linear_attn.original_component
    if hf_layer.allow_neg_eigval:
        # The hook holds the value the kernel uses, the sigmoid times 2.
        assert clean["hook_beta"].max() > 1.0

    # The query and key hooks fire before the GQA expansion, one per key head.
    # The model has fewer key heads than value heads, so the pin can fail.
    n_k_heads, n_v_heads = hf_layer.num_k_heads, hf_layer.num_v_heads
    assert n_k_heads < n_v_heads
    assert clean["hook_q"].shape[1] == n_k_heads
    assert clean["hook_k"].shape[1] == n_k_heads
    repeat = n_v_heads // n_k_heads
    q = (_l2norm(clean["hook_q"]) * hf_layer.head_k_dim**-0.5).repeat_interleave(repeat, dim=1)
    k = _l2norm(clean["hook_k"]).repeat_interleave(repeat, dim=1)
    ablated_beta = clean["hook_beta"].clone()
    ablated_beta[positions, ABLATED_HEAD] = 0.0
    expected = _unrolled_recurrence(q, k, clean["hook_v"], ablated_beta, clean["hook_log_decay"])

    kept: list[torch.Tensor] = []

    def keep(activation: torch.Tensor, hook: HookPoint) -> None:
        kept.append(activation[0].double())

    hooks: list[tuple[str, Hook]] = [
        (f"{prefix}.hook_beta", _ablate_beta(positions)),
        (f"{prefix}.hook_recurrence_out", keep),
    ]
    ablated_logits = _logits(bridge, tokens, hooks)
    (ablated,) = kept

    error = max_relative_error(ablated, expected)
    assert error <= ABLATION_RELATIVE_TOLERANCE, f"max relative error {error:.3e}"
    assert not torch.equal(ablated_logits, clean_logits)
    assert not torch.equal(ablated[:, ABLATED_HEAD], clean_out[:, ABLATED_HEAD])
    if isinstance(positions, slice):
        # From a zero state with no writes, the head's state stays zero.
        assert torch.all(ablated[:, ABLATED_HEAD] == 0)
