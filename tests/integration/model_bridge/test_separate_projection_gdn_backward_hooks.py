"""Backward hooks inside SeparateProjectionGatedDeltaNetBridge.

Each inner hook's backward hook must receive the gradient autograd finds at
that tensor, whether the hook point has a backward hook alone or a forward
hook beside it, and hooking inside the recurrence must not change the
gradient at the layer input. The metric is the difference of two logits at
the last position. Parameters are frozen and the embedding output is the
gradient leaf. Each test runs on tiny OLMo Hybrid and tiny Olmicro models.

The gradient at ``hook_q`` and ``hook_k`` is taken at the query and key
before the kernel's L2 norm and before the GQA expansion, not at the
normalized, scaled values the kernel reads. The bridge has no final-state
hook; ``hook_ssm_state`` fires on the eager scan only and is in the loss
graph there, because the scan reads its output from the hooked trajectory.
"""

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

METRIC_TOKENS = (5, 7)
FP32_RELATIVE_TOLERANCE = 1e-5


@pytest.fixture(scope="module", params=BRIDGE_CASES)
def bridge(request) -> TransformerBridge:
    bridge = tiny_gdn_bridge(request.param)
    bridge.requires_grad_(False)
    return bridge


@pytest.fixture(scope="module")
def tokens() -> torch.Tensor:
    return prompt_tokens()


def _start_gradient(embedding: torch.Tensor, hook: HookPoint) -> torch.Tensor:
    return embedding.detach().requires_grad_(True)


def _metric(bridge: TransformerBridge, tokens: torch.Tensor) -> torch.Tensor:
    logits = bridge(tokens)[0, -1]
    return logits[METRIC_TOKENS[0]] - logits[METRIC_TOKENS[1]]


def _inner_hook_names(layers: list[int], eager_scan: bool) -> list[str]:
    hooks = ["hook_in", *INNER_HOOKS, "hook_out"]
    if eager_scan:
        hooks.append("hook_ssm_state")
    return [f"blocks.{layer}.linear_attn.{hook}" for layer in layers for hook in hooks]


def _backward_hook_gradients(
    bridge: TransformerBridge,
    tokens: torch.Tensor,
    names: list[str],
    forward_names: tuple[str, ...] | list[str] = (),
) -> dict[str, torch.Tensor]:
    """Return what a backward hook on each of ``names`` receives.

    A pass-through forward hook goes on each of ``forward_names`` too.
    """
    gradients: dict[str, torch.Tensor] = {}

    def keep_gradient(gradient: torch.Tensor, hook: HookPoint) -> None:
        assert hook.name not in gradients, hook.name
        gradients[hook.name] = gradient.detach().clone()

    try:
        bridge.add_hook("hook_embed", _start_gradient)
        for name in forward_names:
            bridge.add_hook(name, lambda activation, hook: activation)
        for name in names:
            bridge.add_hook(name, keep_gradient, dir="bwd")
        _metric(bridge, tokens).backward()
    finally:
        bridge.reset_hooks()
    return gradients


def _autograd_gradients(
    bridge: TransformerBridge, tokens: torch.Tensor, names: list[str]
) -> dict[str, torch.Tensor | None]:
    """Return the autograd gradient of the metric at each hooked tensor."""
    activations: dict[str, torch.Tensor] = {}

    def keep_activation(activation: torch.Tensor, hook: HookPoint) -> torch.Tensor:
        activations[hook.name] = activation
        return activation

    try:
        bridge.add_hook("hook_embed", _start_gradient)
        for name in names:
            bridge.add_hook(name, keep_activation)
        metric = _metric(bridge, tokens)
    finally:
        bridge.reset_hooks()
    gradients = torch.autograd.grad(
        metric, [activations[name] for name in names], allow_unused=True
    )
    return dict(zip(names, gradients))


def _assert_matches(actual: torch.Tensor, expected: torch.Tensor) -> None:
    error = max_relative_error(actual, expected)
    assert error <= FP32_RELATIVE_TOLERANCE, f"max relative error {error:.3e}"


@pytest.mark.parametrize("eager_scan", [False, True], ids=["kernel", "eager"])
def test_recurrence_backward_hooks_equal_autograd(
    bridge: TransformerBridge, tokens: torch.Tensor, eager_scan: bool
) -> None:
    """A backward hook alone on each inner hook receives autograd's gradient."""
    names = _inner_hook_names(LINEAR_LAYERS, eager_scan)
    with scan_mode(bridge, eager_scan):
        from_hooks = _backward_hook_gradients(bridge, tokens, names)
        from_autograd = _autograd_gradients(bridge, tokens, names)
    assert sorted(from_hooks) == sorted(names)
    for name in names:
        expected = from_autograd[name]
        assert expected is not None, name
        assert expected.abs().max() > 0, name
        _assert_matches(from_hooks[name], expected)


def test_recurrence_backward_hooks_leave_the_layer_input_gradient_unchanged(
    bridge: TransformerBridge, tokens: torch.Tensor
) -> None:
    """Hooking inside the recurrence changes no gradient upstream of it."""
    layer_inputs = [f"blocks.{layer}.linear_attn.hook_in" for layer in LINEAR_LAYERS]
    inner = [
        f"blocks.{layer}.linear_attn.{hook}" for layer in LINEAR_LAYERS for hook in INNER_HOOKS
    ]
    unhooked = _backward_hook_gradients(bridge, tokens, layer_inputs)
    hooked = _backward_hook_gradients(bridge, tokens, layer_inputs + inner)
    assert sorted(unhooked) == sorted(layer_inputs)
    for name in layer_inputs:
        _assert_matches(hooked[name], unhooked[name])


@pytest.mark.parametrize("eager_scan", [False, True], ids=["kernel", "eager"])
def test_a_recurrence_backward_hook_beside_a_forward_hook_fires(
    bridge: TransformerBridge, tokens: torch.Tensor, eager_scan: bool
) -> None:
    # On the eager scan the names include hook_ssm_state.
    names = _inner_hook_names(LINEAR_LAYERS[-1:], eager_scan)
    with scan_mode(bridge, eager_scan):
        alone = _backward_hook_gradients(bridge, tokens, names)
        beside = _backward_hook_gradients(bridge, tokens, names, forward_names=names)
    assert sorted(beside) == sorted(names)
    for name in names:
        assert torch.equal(beside[name], alone[name]), name
