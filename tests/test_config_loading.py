from pathlib import Path

import pytest

from lorapatch.config import LoRAPatchConfig, load_yaml, nested_get, parse_layer_range


def test_external_paths_and_frozen_values_load(tmp_path: Path):
    config_path = tmp_path / "run.yaml"
    config_path.write_text(
        "paths:\n  base_model: /external/base\n  suspect_adapter: /private/adapter\n"
        "lorapatch:\n  alpha_b: 1.1\n  alpha_o: 0.6\n  layers: '24:31'\n",
        encoding="utf-8",
    )
    payload = load_yaml(config_path)
    assert nested_get(payload, "paths.base_model") == "/external/base"
    assert nested_get(payload, "paths.suspect_adapter") == "/private/adapter"
    assert parse_layer_range(nested_get(payload, "lorapatch.layers")) == (24, 31)
    assert LoRAPatchConfig().alpha_b == 1.1


def test_invalid_layer_range_rejected():
    with pytest.raises(ValueError):
        parse_layer_range("31:24")
