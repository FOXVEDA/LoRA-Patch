"""Base-model and decoder-layer loading."""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def ensure_padding_token(model: Any, tokenizer: Any) -> bool:
    """Install the historical distinct ``<PAD>`` token when needed.

    Returns true when the embedding matrix was resized.
    """

    if tokenizer.pad_token is None or tokenizer.pad_token == tokenizer.eos_token:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})
        model.config.pad_token_id = tokenizer.pad_token_id
        model.resize_token_embeddings(len(tokenizer))
        return True
    model.config.pad_token_id = tokenizer.pad_token_id
    return False


def load_base_model(
    model_path: str,
    *,
    device: str = "cuda",
    local_files_only: bool = True,
) -> tuple[Any, Any]:
    """Load the trusted base in the same FP16 form used by the frozen runs."""

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map=device,
        local_files_only=local_files_only,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=local_files_only,
    )
    tokenizer.padding_side = "left"
    ensure_padding_token(model, tokenizer)
    model.eval()
    return model, tokenizer


def discover_decoder_layers(model: Any) -> list[tuple[int, str, Any]]:
    """Discover ordered decoder blocks without a model-specific attribute path."""

    modules = [
        (name, module)
        for name, module in model.named_modules()
        if type(module).__name__ == "LlamaDecoderLayer"
    ]
    if not modules:
        modules = [
            (name, module)
            for name, module in model.named_modules()
            if "DecoderLayer" in type(module).__name__
        ]
    if not modules:
        raise RuntimeError("No DecoderLayer modules were found in the loaded model")
    return [(index, name, module) for index, (name, module) in enumerate(modules)]
