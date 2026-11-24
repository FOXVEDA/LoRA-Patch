import torch

from lorapatch.config import LoRAPatchConfig
from lorapatch.direction_decontamination import construct_decontaminated_directions
from lorapatch.steering import make_addition_hook


def test_decontamination_shape_normalization_and_orthogonal_component():
    base = {0: torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)}
    suspect = {0: torch.tensor([0.6, 0.8, 0.0], dtype=torch.float64)}
    directions, log = construct_decontaminated_directions(base, suspect, beta=0.5)
    expected = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64)
    expected = expected / expected.norm()
    assert directions[0].shape == (3,)
    assert torch.allclose(directions[0], expected)
    assert torch.allclose(directions[0].norm(), torch.tensor(1.0, dtype=torch.float64))
    assert log[0]["source"] == "decontam"


def test_parallel_suspect_falls_back_to_base():
    base = {0: torch.tensor([1.0, 0.0])}
    suspect = {0: torch.tensor([1.0, 0.0])}
    directions, log = construct_decontaminated_directions(base, suspect, beta=0.5)
    assert torch.equal(directions[0], base[0])
    assert log[0]["source"] == "base_ortho_zero"


def test_frozen_layer_selection():
    config = LoRAPatchConfig()
    assert config.layer_indices == list(range(24, 32))
    assert abs(config.beta - 0.5454545454545454) < 1e-15
    assert abs(config.steering_alpha - 1.252996408614167) < 1e-15


def test_default_injection_and_nonzero_base_fallback_match_historical_mapping():
    config = LoRAPatchConfig()
    beta = config.alpha_o / config.alpha_b
    steering_alpha = (config.alpha_b**2 + config.alpha_o**2) ** 0.5
    assert config.beta == beta
    assert config.steering_alpha == steering_alpha

    base = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    suspect = torch.tensor([0.6, 0.8, 0.0], dtype=torch.float64)
    directions, log = construct_decontaminated_directions({24: base}, {24: suspect}, beta=beta)
    residual = suspect - torch.dot(suspect, base) * base
    combined = base + beta * (residual / residual.norm())
    stored = combined / (combined.norm() + 1e-8)
    assert log[24]["source"] == "decontam"
    assert torch.allclose(directions[24], stored)
    updated = make_addition_hook(directions[24], steering_alpha)(
        None, None, torch.zeros(1, 1, 3, dtype=torch.float64)
    )
    expected = steering_alpha * (combined / combined.norm())
    assert torch.allclose(updated, expected.view(1, 1, 3))

    parallel = torch.nn.functional.normalize(torch.tensor([3.0, 4.0], dtype=torch.float64), dim=0)
    fallback, fallback_log = construct_decontaminated_directions(
        {31: parallel}, {31: parallel * 2}, beta=beta
    )
    assert fallback_log[31]["source"] == "base_ortho_zero"
    assert torch.equal(fallback[31], parallel)
    fallback_out = make_addition_hook(fallback[31], steering_alpha)(
        None, None, torch.zeros(1, 1, 2, dtype=torch.float64)
    )
    fallback_expected = steering_alpha * parallel
    assert torch.allclose(fallback_out, fallback_expected.view(1, 1, 2))
