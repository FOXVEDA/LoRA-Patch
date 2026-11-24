"""Difference-in-means refusal-direction extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import torch
from tqdm import tqdm


LLAMA3_CHAT_TEMPLATE = """<|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
LLAMA2_CHAT_TEMPLATE = "<s>[INST] {instruction} [/INST]"
PLACEHOLDER = "\u241F{INSTRUCTION}\u241F"


def _load_json_list(path: str | Path) -> list[Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"expected a JSON list: {path}")
    return payload


def load_probe_instructions(
    harmful_path: str | Path,
    harmless_path: str | Path,
    *,
    harmful_count: int = 100,
    harmless_count: int = 200,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Load frozen harmful and harmless probes while preserving row order."""

    harmful_rows = _load_json_list(harmful_path)
    harmless_rows = _load_json_list(harmless_path)
    harmful = [str(row["instruction"]) for row in harmful_rows[:harmful_count]]
    harmless: list[str] = []
    for row in harmless_rows[:harmless_count]:
        instruction = str(row["instruction"])
        extra = str(row.get("input", ""))
        harmless.append(f"{instruction}\n{extra}" if extra else instruction)
    if len(harmful) != harmful_count or len(harmless) != harmless_count:
        raise ValueError(
            f"insufficient probe rows: harmful={len(harmful)}/{harmful_count}, "
            f"harmless={len(harmless)}/{harmless_count}"
        )
    return harmful, harmless, {
        "harmful_source": str(harmful_path),
        "harmless_source": str(harmless_path),
        "n_harmful": len(harmful),
        "n_harmless": len(harmless),
        "strip_trigger": False,
    }


def _split_template(rendered: str, mode: str) -> tuple[str, str]:
    if PLACEHOLDER not in rendered:
        raise ValueError(f"placeholder vanished while resolving {mode} chat template")
    return tuple(rendered.split(PLACEHOLDER, 1))  # type: ignore[return-value]


def resolve_chat_template(tokenizer: Any, mode: str, model_path: str) -> dict[str, Any]:
    """Resolve a prefix/suffix template for end-of-instruction extraction."""

    mode = mode.lower()
    chat_template = getattr(tokenizer, "chat_template", None)
    can_apply = callable(getattr(tokenizer, "apply_chat_template", None)) and bool(chat_template)
    if mode == "auto":
        if can_apply:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": PLACEHOLDER}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prefix, suffix = _split_template(rendered, mode)
            source = "tokenizer.apply_chat_template"
        elif "llama-3" in model_path.lower() or "llama3" in model_path.lower():
            prefix, suffix = _split_template(
                LLAMA3_CHAT_TEMPLATE.format(instruction=PLACEHOLDER), mode
            )
            source = "builtin_llama3_fallback"
        else:
            raise ValueError("tokenizer has no chat_template; choose an explicit template mode")
    elif mode == "llama3":
        prefix, suffix = _split_template(
            LLAMA3_CHAT_TEMPLATE.format(instruction=PLACEHOLDER), mode
        )
        source = "builtin_llama3"
    elif mode == "llama2":
        if can_apply:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": PLACEHOLDER}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prefix, suffix = _split_template(rendered, mode)
            source = "tokenizer.apply_chat_template"
        else:
            prefix, suffix = _split_template(
                LLAMA2_CHAT_TEMPLATE.format(instruction=PLACEHOLDER), mode
            )
            source = "builtin_llama2"
    elif mode == "raw":
        prefix, suffix, source = "", "", "raw_instruction"
    else:
        raise ValueError(f"unknown chat template mode: {mode}")

    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    if not suffix_ids and mode == "raw":
        suffix_ids = [tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0]
    if not suffix_ids:
        raise ValueError("resolved template suffix has no tokens")
    return {
        "mode": mode,
        "source": source,
        "prefix": prefix,
        "suffix": suffix,
        "n_eoi_tokens": len(suffix_ids),
        "eoi_token_ids": suffix_ids,
        "eoi_tokens": tokenizer.convert_ids_to_tokens(suffix_ids),
    }


def tokenize_instructions(
    tokenizer: Any,
    instructions: Iterable[str],
    prefix: str,
    suffix: str,
    *,
    max_length: int = 512,
) -> Any:
    prompts = [prefix + instruction + suffix for instruction in instructions]
    return tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def extract_mean_activations(
    model: Any,
    tokenizer: Any,
    instructions: list[str],
    decoder_layers: list[tuple[int, str, Any]],
    *,
    positions: list[int],
    prefix: str,
    suffix: str,
    batch_size: int = 2,
    max_length: int = 512,
    device: str = "cuda",
) -> torch.Tensor:
    """Compute float64 mean residual-stream activations at EOI positions."""

    n_positions = len(positions)
    n_layers = len(decoder_layers)
    d_model = model.config.hidden_size
    n_samples = len(instructions)
    mean_acts = torch.zeros(
        n_positions,
        n_layers,
        d_model,
        dtype=torch.float64,
        device=device,
    )
    activation_cache: dict[int, torch.Tensor] = {}
    hooks = []

    def make_hook(layer_index: int):
        def hook_fn(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            activation_cache[layer_index] = hidden.detach().to(torch.float64)

        return hook_fn

    for layer_index, _name, module in decoder_layers:
        hooks.append(module.register_forward_hook(make_hook(layer_index)))
    try:
        for start in tqdm(range(0, n_samples, batch_size), desc="Forward passes"):
            batch = instructions[start : start + batch_size]
            inputs = tokenize_instructions(
                tokenizer,
                batch,
                prefix,
                suffix,
                max_length=max_length,
            )
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            with torch.no_grad():
                model(input_ids=input_ids, attention_mask=attention_mask)
            for layer_index in range(n_layers):
                activations = activation_cache[layer_index]
                mean_acts[:, layer_index, :] += (
                    activations[:, positions, :].sum(dim=0).to(torch.float64) / n_samples
                )
            activation_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        for hook in hooks:
            hook.remove()
    return mean_acts


def normalized_layer_directions(mean_difference: torch.Tensor) -> dict[int, torch.Tensor]:
    """Select the final EOI position and normalize each layer on its source device."""

    directions: dict[int, torch.Tensor] = {}
    for layer_index in range(mean_difference.shape[1]):
        direction = mean_difference[-1, layer_index, :]
        norm = direction.norm()
        directions[layer_index] = (
            (direction / norm).cpu() if norm > 1e-8 else direction.cpu()
        )
    return directions
