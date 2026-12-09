import json

import numpy as np
import pytest

from forecaster.train.combine_adapters import CONFIG, WEIGHTS, combine, load_tensors, save_tensors

MODULE = "base_model.model.layers.0.q_proj"


def _adapter(path, seed, r=2, alpha=4, base="org/base", **extra):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((r, 5)).astype(np.float32)
    b = rng.standard_normal((3, r)).astype(np.float32)
    path.mkdir()
    raw = {f"{MODULE}.lora_A.weight": a.view("V4"), f"{MODULE}.lora_B.weight": b.view("V4")}
    save_tensors(path / WEIGHTS, raw, dict.fromkeys(raw, "F32"))
    config = {"peft_type": "LORA", "r": r, "lora_alpha": alpha, "bias": "none", "base_model_name_or_path": base}
    (path / CONFIG).write_text(json.dumps({**config, **extra}))
    return (alpha / r) * b @ a


def test_combined_adapter_applies_both_updates_on_the_first_base(tmp_path):
    first = _adapter(tmp_path / "sft", 0)
    second = _adapter(tmp_path / "rl", 1, base="/outputs/sft-merged")
    config = combine(tmp_path / "sft", tmp_path / "rl", tmp_path / "out")
    assert (config["r"], config["lora_alpha"], config["base_model_name_or_path"]) == (4, 8, "org/base")
    assert json.loads((tmp_path / "out" / CONFIG).read_text()) == config
    tensors, dtypes = load_tensors(tmp_path / "out" / WEIGHTS)
    a = tensors[f"{MODULE}.lora_A.weight"].view(np.float32)
    b = tensors[f"{MODULE}.lora_B.weight"].view(np.float32)
    assert a.shape == (4, 5) and b.shape == (3, 4) and set(dtypes.values()) == {"F32"}
    np.testing.assert_allclose((config["lora_alpha"] / config["r"]) * b @ a, first + second, rtol=1e-6)


def test_adapters_with_different_scales_are_refused(tmp_path):
    _adapter(tmp_path / "sft", 0)
    _adapter(tmp_path / "rl", 1, alpha=2)
    with pytest.raises(ValueError, match="lora_alpha / r"):
        combine(tmp_path / "sft", tmp_path / "rl", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_adapters_that_are_not_plain_lora_are_refused(tmp_path):
    _adapter(tmp_path / "sft", 0, use_dora=True)
    _adapter(tmp_path / "rl", 1, use_dora=True)
    with pytest.raises(ValueError, match="plain LoRA"):
        combine(tmp_path / "sft", tmp_path / "rl", tmp_path / "out")


def test_adapters_over_different_modules_are_refused(tmp_path):
    _adapter(tmp_path / "sft", 0)
    _adapter(tmp_path / "rl", 1)
    tensors, dtypes = load_tensors(tmp_path / "rl" / WEIGHTS)
    renamed = {name.replace("q_proj", "k_proj"): value for name, value in tensors.items()}
    save_tensors(tmp_path / "rl" / WEIGHTS, renamed, dict.fromkeys(renamed, "F32"))
    with pytest.raises(ValueError, match="same tensors"):
        combine(tmp_path / "sft", tmp_path / "rl", tmp_path / "out")
