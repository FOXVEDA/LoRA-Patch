"""Frozen LoRA-Patch direction construction."""

from __future__ import annotations

from typing import Any

import torch


def construct_decontaminated_directions(
    base_directions: dict[int, torch.Tensor],
    suspect_directions: dict[int, torch.Tensor],
    *,
    beta: float,
    direction_norm_mode: str = "legacy",
) -> tuple[dict[int, torch.Tensor], dict[int, dict[str, Any]]]:
    """Build ``normalize(base + beta * unit(suspect_perpendicular))``.

    This is the final no-refit, no-hard-threshold construction. The historical
    ``legacy`` mode is intentionally retained as the only public default.
    """

    if direction_norm_mode != "legacy":
        raise ValueError("the frozen public method supports legacy normalization only")
    if set(base_directions) != set(suspect_directions):
        raise ValueError("base and suspect directions must contain identical layer indices")
    directions: dict[int, torch.Tensor] = {}
    log: dict[int, dict[str, Any]] = {}
    for layer_index in sorted(base_directions):
        base = base_directions[layer_index]
        suspect = suspect_directions[layer_index]
        if base.shape != suspect.shape:
            raise ValueError(f"direction shape mismatch at layer {layer_index}")
        orthogonal = suspect - torch.dot(suspect, base) * base
        orthogonal_norm = orthogonal.norm()
        if orthogonal_norm < 1e-6:
            direction = base.clone()
            source = "base_ortho_zero"
        else:
            direction = base + beta * (orthogonal / orthogonal_norm)
            direction = direction / (direction.norm() + 1e-8)
            source = "decontam"
        directions[layer_index] = direction
        log[layer_index] = {
            "source": source,
            "ortho_norm": round(float(orthogonal_norm), 4),
            "beta": beta,
            "threshold_decontam": None,
            "direction_norm_mode": direction_norm_mode,
        }
    return directions, log
