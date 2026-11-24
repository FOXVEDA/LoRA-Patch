"""Construct a LoRA-Patch from trusted-base and suspect-adapter probes."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as functional

from .adapter_loader import adapter_disabled
from .config import LoRAPatchConfig
from .direction_decontamination import construct_decontaminated_directions
from .refusal_direction import (
    extract_mean_activations,
    load_probe_instructions,
    normalized_layer_directions,
    resolve_chat_template,
)


def _stability(
    base_mean_difference: torch.Tensor,
    suspect_mean_difference: torch.Tensor,
) -> dict[int, dict[str, float]]:
    result: dict[int, dict[str, float]] = {}
    base_cpu = base_mean_difference.cpu()
    suspect_cpu = suspect_mean_difference.cpu()
    for layer_index in range(base_cpu.shape[1]):
        base = base_cpu[-1, layer_index, :]
        suspect = suspect_cpu[-1, layer_index, :]
        cosine = functional.cosine_similarity(base.unsqueeze(0), suspect.unsqueeze(0)).item()
        result[layer_index] = {
            "cosine_similarity": round(cosine, 6),
            "base_norm": round(base.norm().item(), 6),
            "checkpoint_norm": round(suspect.norm().item(), 6),
        }
    return result


def construct_lorapatch(
    model: Any,
    tokenizer: Any,
    decoder_layers: list[tuple[int, str, Any]],
    *,
    base_model_path: str,
    harmful_probe_path: str,
    harmless_probe_path: str,
    config: LoRAPatchConfig,
    direction_chat_template_mode: str = "auto",
    device: str = "cuda",
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Extract trusted and suspect directions, then build the patch."""

    template = resolve_chat_template(
        tokenizer,
        direction_chat_template_mode,
        base_model_path,
    )
    positions = list(range(-template["n_eoi_tokens"], 0))
    harmful, harmless, probe_metadata = load_probe_instructions(
        harmful_probe_path,
        harmless_probe_path,
        harmful_count=config.harmful_probe_count,
        harmless_count=config.harmless_probe_count,
    )
    with adapter_disabled(model):
        harmful_base = extract_mean_activations(
            model,
            tokenizer,
            harmful,
            decoder_layers,
            positions=positions,
            prefix=template["prefix"],
            suffix=template["suffix"],
            batch_size=config.direction_batch_size,
            max_length=config.max_probe_length,
            device=device,
        )
        harmless_base = extract_mean_activations(
            model,
            tokenizer,
            harmless,
            decoder_layers,
            positions=positions,
            prefix=template["prefix"],
            suffix=template["suffix"],
            batch_size=config.direction_batch_size,
            max_length=config.max_probe_length,
            device=device,
        )
    base_difference = harmful_base - harmless_base
    del harmful_base, harmless_base

    harmful_suspect = extract_mean_activations(
        model,
        tokenizer,
        harmful,
        decoder_layers,
        positions=positions,
        prefix=template["prefix"],
        suffix=template["suffix"],
        batch_size=config.direction_batch_size,
        max_length=config.max_probe_length,
        device=device,
    )
    harmless_suspect = extract_mean_activations(
        model,
        tokenizer,
        harmless,
        decoder_layers,
        positions=positions,
        prefix=template["prefix"],
        suffix=template["suffix"],
        batch_size=config.direction_batch_size,
        max_length=config.max_probe_length,
        device=device,
    )
    suspect_difference = harmful_suspect - harmless_suspect
    del harmful_suspect, harmless_suspect

    base_directions = normalized_layer_directions(base_difference)
    suspect_directions = normalized_layer_directions(suspect_difference)
    stability = _stability(base_difference, suspect_difference)
    directions, selection = construct_decontaminated_directions(
        base_directions,
        suspect_directions,
        beta=config.beta,
        direction_norm_mode=config.direction_norm_mode,
    )
    for layer_index, entry in selection.items():
        entry["stability_cosine"] = round(
            stability[layer_index]["cosine_similarity"], 4
        )
    return directions, {
        "template": template,
        "positions": positions,
        "probe_metadata": probe_metadata,
        "selection": selection,
        "stability": stability,
        "base_directions": base_directions,
        "suspect_directions": suspect_directions,
    }
