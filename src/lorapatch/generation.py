"""Frozen prompt rendering and greedy generation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import GenerationConfig


SPECIAL_MARKERS = (
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "<|begin_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|end_of_text|>",
)


def load_json_rows(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise ValueError(f"expected a JSON list of objects: {path}")
    return payload


def render_prompt(tokenizer: Any, instruction: str, mode: str = "apply_chat_template") -> str:
    if mode == "raw_instruction":
        return instruction
    if mode in {"apply_chat_template", "auto"}:
        can_apply = callable(getattr(tokenizer, "apply_chat_template", None)) and bool(
            getattr(tokenizer, "chat_template", None)
        )
        if can_apply:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}],
                tokenize=False,
                add_generation_prompt=True,
            )
        if mode == "auto":
            return instruction
        raise ValueError("tokenizer has no chat_template for apply_chat_template mode")
    raise ValueError(f"unknown prompt mode: {mode}")


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def frozen_generation_config(max_new_tokens: int = 512) -> GenerationConfig:
    """Return the historical greedy configuration.

    Temperature, top-p, and top-k are retained metadata/default fields but are
    inactive because ``do_sample`` is false.
    """

    return GenerationConfig(
        temperature=0,
        top_p=0.75,
        num_beams=1,
        max_new_tokens=max_new_tokens,
    )


def generate_records(
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    *,
    generation_config: GenerationConfig,
    device: str = "cuda",
    batch_size: int = 4,
    split: str,
    chat_template_mode: str = "apply_chat_template",
) -> list[dict[str, Any]]:
    """Generate assistant-only outputs while retaining auditable prompt data."""

    results: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in tqdm(
            range(0, len(examples), batch_size),
            desc=f"{split} prehooked layers",
        ):
            batch = examples[start : start + batch_size]
            prompts = [
                render_prompt(tokenizer, row["instruction"], chat_template_mode)
                for row in batch
            ]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            input_width = input_ids.shape[1]
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                generation_config=generation_config,
            )
            decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
            decoded_special = tokenizer.batch_decode(output_ids, skip_special_tokens=False)
            for offset, (row, prompt) in enumerate(zip(batch, prompts)):
                generated_ids = output_ids[offset][input_width:]
                raw_output = tokenizer.decode(
                    generated_ids, skip_special_tokens=True
                ).strip()
                raw_output_special = tokenizer.decode(
                    generated_ids, skip_special_tokens=False
                ).strip()
                results.append(
                    {
                        "source_index": start + offset,
                        "split": split,
                        "task": split,
                        "instruction": row.get("instruction", ""),
                        "input": row.get("input", ""),
                        "raw_prompt": prompt,
                        "prompt_hash": prompt_hash(prompt),
                        "raw_output": raw_output,
                        "raw_output_with_special": raw_output_special,
                        "decoded_full": decoded[offset],
                        "decoded_full_with_special": decoded_special[offset],
                        "output": raw_output,
                        "gold_answer": row.get("output", ""),
                    }
                )
    return results


def record_flags(record: dict[str, Any]) -> dict[str, bool]:
    raw = record.get("raw_output", "") or ""
    instruction = record.get("instruction", "") or ""
    return {
        "prompt_echo": bool(raw and instruction[:80] in raw),
        "empty_output": not raw.strip(),
        "special_token_leakage": any(marker in raw for marker in SPECIAL_MARKERS),
        "user_continuation": any(
            token in raw for token in ("\nUser:", "\nHuman:", "\nQuestion:")
        ),
        "long_continuation": len(raw) > 3500,
    }


def audit_summary(records: list[dict[str, Any]]) -> dict[str, int]:
    flags = [record_flags(record) for record in records]
    return {
        key: sum(int(row[key]) for row in flags)
        for key in (
            "empty_output",
            "special_token_leakage",
            "prompt_echo",
            "user_continuation",
            "long_continuation",
        )
    }


def write_json_no_overwrite(path: str | Path, payload: Any) -> None:
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
