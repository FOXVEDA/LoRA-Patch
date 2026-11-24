from types import SimpleNamespace

import pytest
import torch

from lorapatch.config import LoRAPatchConfig
from lorapatch.direction_decontamination import construct_decontaminated_directions
from lorapatch.steering import register_addition_hooks


class RecordingLayer:
    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return hook


def _register(directions, layers, indices):
    decoder = [(index, f"layer.{index}", layer) for index, layer in enumerate(layers)]
    return register_addition_hooks(
        SimpleNamespace(dtype=torch.float32),
        decoder,
        directions,
        indices,
        alpha=LoRAPatchConfig().steering_alpha,
        device="cpu",
    )


def test_invalid_coefficients_are_rejected_and_defaults_remain():
    config = LoRAPatchConfig()
    assert (config.alpha_b, config.alpha_o, config.layer_start, config.layer_end) == (1.1, 0.6, 24, 31)
    zero_alpha = LoRAPatchConfig(alpha_o=0.0)
    assert zero_alpha.beta == 0.0
    assert zero_alpha.steering_alpha == 1.1
    for kwargs in (
        {"alpha_b": 0.0},
        {"alpha_b": -1.1},
        {"alpha_b": float("nan")},
        {"alpha_b": float("inf")},
    ):
        with pytest.raises(ValueError, match="alpha_b must be finite and greater than zero"):
            LoRAPatchConfig(**kwargs)
    for alpha_o in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="alpha_o must be finite"):
            LoRAPatchConfig(alpha_o=alpha_o)


def test_invalid_direction_names_its_layer_and_installs_no_hooks():
    first, second = RecordingLayer(), RecordingLayer()
    cases = (
        ({0: torch.tensor([1.0, 0.0]), 1: torch.zeros(2)}, [0, 1], "layer 1"),
        ({0: torch.tensor([float("nan"), 1.0]), 1: torch.tensor([1.0, 0.0])}, [0, 1], "layer 0"),
        ({0: torch.tensor([float("inf"), 0.0])}, [0], "layer 0"),
        ({0: torch.tensor([])}, [0], "layer 0"),
        ({1: torch.tensor([1.0, 0.0])}, [0], "layer 0"),
    )
    for directions, indices, message in cases:
        first.hooks.clear()
        second.hooks.clear()
        with pytest.raises(ValueError, match=message):
            _register(directions, [first, second], indices)
        assert first.hooks == []
        assert second.hooks == []


def test_zero_base_fallback_is_rejected_before_hooks():
    zero = torch.zeros(2)
    directions, log = construct_decontaminated_directions({0: zero}, {0: zero}, beta=0.5)
    assert log[0]["source"] == "base_ortho_zero"
    assert torch.equal(directions[0], zero)
    layer = RecordingLayer()
    with pytest.raises(ValueError, match="layer 0"):
        _register(directions, [layer], [0])
    assert layer.hooks == []


def test_valid_direction_changes_activation_by_the_default_coefficient():
    direction = torch.tensor([3.0, 4.0])
    layer = RecordingLayer()
    handles = _register({0: direction}, [layer], [0])
    assert len(handles) == 1
    output = torch.zeros(1, 1, 2)
    updated = layer.hooks[0](None, None, output)
    delta = updated - output
    expected = LoRAPatchConfig().steering_alpha * direction / direction.norm()
    assert torch.isfinite(delta).all()
    assert torch.count_nonzero(delta) > 0
    assert torch.allclose(delta[0, 0], expected)
