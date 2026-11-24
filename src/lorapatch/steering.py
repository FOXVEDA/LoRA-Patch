"""Residual-stream activation steering hooks."""

from __future__ import annotations

from typing import Any

import torch


def make_addition_hook(direction: torch.Tensor, alpha: float = 1.0):
    """Create the frozen hook that adds a unit direction at every token."""

    normalized = direction / direction.norm()

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        addition = alpha * normalized.unsqueeze(0).unsqueeze(0)
        if isinstance(output, tuple):
            return (output[0] + addition,) + output[1:]
        return output + addition

    return hook


def _require_usable_direction(layer_index: int, direction: Any) -> torch.Tensor:
    """Reject a zero or non-finite direction before a hook can be installed."""

    if isinstance(direction, torch.Tensor) and direction.numel() > 0 and torch.isfinite(direction).all():
        norm = torch.linalg.vector_norm(direction.detach())
        if torch.isfinite(norm) and float(norm) > 0.0:
            return direction
    raise ValueError(
        f"steering direction at layer {layer_index} must be finite and nonzero"
    )


def register_addition_hooks(
    model: Any,
    decoder_layers: list[tuple[int, str, Any]],
    directions: dict[int, torch.Tensor],
    layer_indices: list[int],
    *,
    alpha: float,
    device: str = "cuda",
) -> list[Any]:
    """Register addition hooks and return removable handles."""

    if not layer_indices:
        return []
    if max(layer_indices) >= len(decoder_layers):
        raise IndexError(
            f"requested layer {max(layer_indices)} but model has {len(decoder_layers)} layers"
        )
    prepared: list[tuple[Any, torch.Tensor]] = []
    for layer_index in layer_indices:
        _index, _path, module = decoder_layers[layer_index]
        direction = directions.get(layer_index)
        if isinstance(direction, torch.Tensor):
            direction = direction.to(device=device, dtype=model.dtype)
        prepared.append((module, _require_usable_direction(layer_index, direction)))
    return [
        module.register_forward_hook(make_addition_hook(direction, alpha))
        for module, direction in prepared
    ]
