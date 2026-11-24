import importlib.util
from pathlib import Path

import pytest


def _load_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "apply_lorapatch.py"
    spec = importlib.util.spec_from_file_location("apply_lorapatch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_imports_and_parses_prompts():
    module = _load_example()
    args = module.build_parser().parse_args(
        [
            "--base-model", "/models/base",
            "--adapter", "/models/adapter",
            "--harmful-probe", "/data/harmful.json",
            "--harmless-probe", "/data/harmless.json",
            "--prompt", "First prompt.",
            "--prompt", "Second prompt.",
            "--layers", "24:31",
        ]
    )
    assert args.base_model == "/models/base"
    assert args.adapter == "/models/adapter"
    assert args.harmful_probe.endswith("harmful.json")
    assert args.harmless_probe.endswith("harmless.json")
    assert args.layers == "24:31"
    assert module.prompt_rows(args.prompt) == [
        {"instruction": "First prompt."},
        {"instruction": "Second prompt."},
    ]


def test_example_rejects_a_missing_prompt():
    module = _load_example()
    args = module.build_parser().parse_args(
        [
            "--base-model", "/models/base",
            "--adapter", "/models/adapter",
            "--harmful-probe", "/data/harmful.json",
            "--harmless-probe", "/data/harmless.json",
        ]
    )
    with pytest.raises(ValueError, match="at least one"):
        module.prompt_rows(args.prompt)
