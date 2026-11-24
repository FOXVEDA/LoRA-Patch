import torch
import pytest

from lorapatch.adapter_loader import load_suspect_model, require_local_safetensors_adapter


def _write_adapter(root, *, config=True, safetensors=True, bin_weights=False, bin_bytes=b"not a torch serialization"):
    root.mkdir()
    if config:
        (root / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    if safetensors:
        (root / "adapter_model.safetensors").write_bytes(b"unchecked-by-the-guard")
    if bin_weights:
        (root / "adapter_model.bin").write_bytes(bin_bytes)
    return root


def test_bin_only_adapter_fails_before_deserialization(tmp_path, monkeypatch):
    adapter = _write_adapter(tmp_path / "adapter", safetensors=False, bin_weights=True)
    calls = []

    def record(name):
        def _called(*_args, **_kwargs):
            calls.append(name)
            raise AssertionError(name)

        return _called

    monkeypatch.setattr("lorapatch.adapter_loader.load_base_model", record("base"))
    monkeypatch.setattr("lorapatch.adapter_loader.PeftModel.from_pretrained", record("peft"))
    monkeypatch.setattr(torch, "load", record("torch.load"))

    with pytest.raises(ValueError, match="adapter_model.safetensors"):
        load_suspect_model("/models/base", str(adapter))
    assert calls == []


def test_adapter_path_must_be_a_directory_with_both_files(tmp_path, monkeypatch):
    missing = tmp_path / "missing"
    text_file = tmp_path / "adapter.txt"
    text_file.write_text("adapter", encoding="utf-8")
    config_only = _write_adapter(tmp_path / "config-only", safetensors=False)
    weights_only = _write_adapter(tmp_path / "weights-only", config=False)
    calls = []
    monkeypatch.setattr(
        "lorapatch.adapter_loader.load_base_model",
        lambda *_args, **_kwargs: calls.append("base"),
    )

    for path in (missing, text_file, config_only, weights_only):
        with pytest.raises(ValueError, match="adapter_config.json and adapter_model.safetensors"):
            load_suspect_model("/models/base", str(path))
    assert calls == []


def test_complete_safetensors_directory_is_accepted_before_model_load(tmp_path, monkeypatch):
    adapter = _write_adapter(tmp_path / "adapter")
    resolved = require_local_safetensors_adapter(str(adapter))
    assert resolved == adapter.resolve()

    def reach_base(*_args, **_kwargs):
        raise RuntimeError("base load reached")

    monkeypatch.setattr("lorapatch.adapter_loader.load_base_model", reach_base)
    with pytest.raises(RuntimeError, match="base load reached"):
        load_suspect_model("/models/base", str(adapter))


def test_pinned_peft_loads_safetensors_and_does_not_deserialize_bin(tmp_path, monkeypatch):
    import peft
    from peft.utils.save_and_load import load_peft_weights
    from safetensors.torch import save_file

    assert peft.__version__ == "0.12.0"
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    weight = torch.tensor([1.25, -0.5])
    save_file({"lora.weight": weight}, adapter / "adapter_model.safetensors")
    (adapter / "adapter_model.bin").write_bytes(b"not a torch serialization")

    def refuse_deserialize(*_args, **_kwargs):
        raise AssertionError("PEFT deserialized adapter_model.bin")

    monkeypatch.setattr(torch, "load", refuse_deserialize)
    loaded = load_peft_weights(str(adapter), device="cpu")
    assert torch.equal(loaded["lora.weight"], weight)
