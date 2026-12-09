"""Fold two stacked LoRA adapters into one that loads on the first one's base model.

RL trains its adapter on the SFT model with the SFT adapter merged in, so the trained model is the base plus two
low-rank updates. Stacking the factors (A row-wise, B column-wise) gives one adapter of the summed rank with the
same update, which a server loads beside the public base model.
"""

import argparse
import json
import logging
import struct
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
# Element width in bytes: the factors are stacked as raw elements, so no dtype is ever converted.
ITEMSIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}


def load_tensors(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """A safetensors file's tensors as arrays of raw elements, and each tensor's dtype name."""
    raw = path.read_bytes()
    (size,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + size])
    header.pop("__metadata__", None)
    data = memoryview(raw)[8 + size :]
    tensors, dtypes = {}, {}
    for name, entry in header.items():
        begin, end = entry["data_offsets"]
        tensors[name] = np.frombuffer(data[begin:end], dtype=f"V{ITEMSIZE[entry['dtype']]}").reshape(entry["shape"])
        dtypes[name] = entry["dtype"]
    return tensors, dtypes


def save_tensors(path: Path, tensors: dict[str, np.ndarray], dtypes: dict[str, str]) -> None:
    header: dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name in sorted(tensors):
        size = tensors[name].nbytes
        header[name] = {
            "dtype": dtypes[name],
            "shape": list(tensors[name].shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(encoded)) + encoded)
        for name in sorted(tensors):
            f.write(np.ascontiguousarray(tensors[name]).tobytes())


def combine(first: Path, second: Path, out: Path) -> dict:
    """Write the adapter that applies ``first`` and ``second`` together; returns its config.

    Raises ValueError when the two do not adapt the same modules with the same scale, since stacked factors share
    one ``lora_alpha / r``.
    """
    configs = [json.loads((d / CONFIG).read_text()) for d in (first, second)]
    for key in ("peft_type", "use_rslora", "use_dora", "bias", "fan_in_fan_out", "modules_to_save"):
        if configs[0].get(key) != configs[1].get(key):
            raise ValueError(f"the adapters differ in {key}: {configs[0].get(key)!r} and {configs[1].get(key)!r}")
    if configs[0].get("use_rslora") or configs[0].get("use_dora") or configs[0].get("bias") != "none":
        raise ValueError("only plain LoRA adapters without bias, rsLoRA or DoRA can be stacked")
    scales = [c["lora_alpha"] / c["r"] for c in configs]
    if scales[0] != scales[1] or any(c.get("rank_pattern") or c.get("alpha_pattern") for c in configs):
        raise ValueError(
            f"the adapters scale their updates differently: lora_alpha / r is {scales[0]} and {scales[1]}"
        )
    (a, a_types), (b, b_types) = (load_tensors(d / WEIGHTS) for d in (first, second))
    if set(a) != set(b) or a_types != b_types:
        raise ValueError("the adapters do not hold the same tensors: they adapt different modules or dtypes")
    stacked = {name: np.concatenate([a[name], b[name]], axis=0 if ".lora_A." in name else 1) for name in a}
    rank = configs[0]["r"] + configs[1]["r"]
    config = {**configs[0], "r": rank, "lora_alpha": configs[0]["lora_alpha"] + configs[1]["lora_alpha"]}
    out.mkdir(parents=True, exist_ok=True)
    save_tensors(out / WEIGHTS, stacked, a_types)
    (out / CONFIG).write_text(json.dumps(config, indent=2) + "\n")
    return config


def cli(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", type=Path, required=True, help="The adapter trained on the base model.")
    parser.add_argument("--second", type=Path, required=True, help="The adapter trained on base plus the first.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    return combine(args.first, args.second, args.out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    combined = cli()
    logger.info(
        "rank %s, lora_alpha %s, on %s", combined["r"], combined["lora_alpha"], combined["base_model_name_or_path"]
    )
