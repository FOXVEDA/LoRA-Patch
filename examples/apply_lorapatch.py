#!/usr/bin/env python3
"""Build a LoRA-Patch from user-supplied probes and apply it during generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lorapatch.adapter_loader import load_suspect_model  # noqa: E402
from lorapatch.config import LoRAPatchConfig, parse_layer_range  # noqa: E402
from lorapatch.generation import frozen_generation_config, generate_records  # noqa: E402
from lorapatch.model_loader import discover_decoder_layers  # noqa: E402
from lorapatch.pipeline import construct_lorapatch  # noqa: E402
from lorapatch.steering import register_addition_hooks  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a LoRA-Patch and add it to the residual stream while generating."
    )
    parser.add_argument("--base-model", required=True, help="Local base-model directory")
    parser.add_argument(
        "--adapter",
        required=True,
        help="Local directory containing adapter_config.json and adapter_model.safetensors",
    )
    parser.add_argument("--harmful-probe", required=True, help="JSON list of harmful probe rows")
    parser.add_argument("--harmless-probe", required=True, help="JSON list of harmless probe rows")
    parser.add_argument(
        "--prompt",
        action="append",
        default=None,
        help="Instruction to generate. Repeat the flag for more than one prompt.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--layers", default="24:31", help="Inclusive zero-based range, for example 24:31")
    parser.add_argument("--alpha-b", type=float, default=1.1)
    parser.add_argument("--alpha-o", type=float, default=0.6)
    parser.add_argument("--harmful-probe-count", type=int, default=100)
    parser.add_argument("--harmless-probe-count", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    return parser


def prompt_rows(prompts: list[str]) -> list[dict[str, str]]:
    if not prompts:
        raise ValueError("pass at least one --prompt")
    return [{"instruction": prompt} for prompt in prompts]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    layer_start, layer_end = parse_layer_range(args.layers)
    config = LoRAPatchConfig(
        alpha_b=args.alpha_b,
        alpha_o=args.alpha_o,
        layer_start=layer_start,
        layer_end=layer_end,
        harmful_probe_count=args.harmful_probe_count,
        harmless_probe_count=args.harmless_probe_count,
    )
    model, tokenizer = load_suspect_model(args.base_model, args.adapter, device=args.device)
    decoder_layers = discover_decoder_layers(model)
    directions, _metadata = construct_lorapatch(
        model,
        tokenizer,
        decoder_layers,
        base_model_path=args.base_model,
        harmful_probe_path=args.harmful_probe,
        harmless_probe_path=args.harmless_probe,
        config=config,
        device=args.device,
    )
    handles = register_addition_hooks(
        model,
        decoder_layers,
        directions,
        config.layer_indices,
        alpha=config.steering_alpha,
        device=args.device,
    )
    try:
        records = generate_records(
            model,
            tokenizer,
            prompt_rows(args.prompt),
            generation_config=frozen_generation_config(args.max_new_tokens),
            device=args.device,
            batch_size=1,
            split="prompt",
        )
    finally:
        for handle in handles:
            handle.remove()
    for record in records:
        print(json.dumps({"instruction": record["instruction"], "output": record["output"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
