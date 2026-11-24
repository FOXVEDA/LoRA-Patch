"""PEFT adapter loading and trusted-base adapter disabling."""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from peft import PeftModel

from .model_loader import load_base_model

ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"


def require_local_safetensors_adapter(adapter_path: str) -> Path:
    """Require a local adapter directory before any model or PEFT load.

    PEFT 0.12.0 deserializes ``adapter_model.bin`` with ``torch.load`` when no
    safetensors file is present. This check rejects that directory first.
    """

    path = Path(adapter_path)
    config_file = path / ADAPTER_CONFIG_NAME
    weights_file = path / ADAPTER_WEIGHTS_NAME
    if not path.is_dir() or not config_file.is_file() or not weights_file.is_file():
        raise ValueError(
            "adapter path must be a local directory containing "
            f"{ADAPTER_CONFIG_NAME} and {ADAPTER_WEIGHTS_NAME}; "
            "refusing to load the base model or deserialize weights: "
            f"{adapter_path}"
        )
    return path


def load_suspect_model(
    base_model_path: str,
    adapter_path: str,
    *,
    device: str = "cuda",
    local_files_only: bool = True,
) -> tuple[Any, Any]:
    """Load a trusted base and attach a suspect LoRA-compatible PEFT adapter."""

    require_local_safetensors_adapter(adapter_path)
    model, tokenizer = load_base_model(
        base_model_path,
        device=device,
        local_files_only=local_files_only,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def adapter_disabled(model: Any) -> AbstractContextManager[Any]:
    """Return PEFT's adapter-disabled context for trusted-base extraction."""

    if not hasattr(model, "disable_adapter"):
        raise RuntimeError(
            "Loaded model does not expose disable_adapter(); a trusted-base direction "
            "cannot be extracted from the attached suspect model"
        )
    return model.disable_adapter()
