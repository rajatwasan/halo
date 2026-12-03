import json
import re
from pathlib import Path

import yaml

from forecaster.sft.build_sft import export_rows

REPO = Path(__file__).resolve().parents[3]
SFT = yaml.safe_load((REPO / "forecaster/configs/sft-gemma4-forecaster.yaml").read_text())
RL = yaml.safe_load((REPO / "forecaster/configs/rl-gemma4-forecaster.yaml").read_text())


def _known_keys() -> set[str]:
    """Keys Halo declares: those its configuration reference tables, plus every top-level key a shipped Gemma 4 or
    LoRA recipe sets (upstream TrainingArguments and PEFT fields). Halo refuses a key no config declares."""
    reference = (REPO / "agent-docs/reference/configuration-reference.md").read_text()
    keys = set(re.findall(r"^\| `(\w+)` \|", reference, re.MULTILINE))
    for path in [*REPO.glob("examples/sft/gemma4/*.yaml"), *REPO.glob("examples/sft/*/*lora*.yaml")]:
        keys |= set(yaml.safe_load(path.read_text()))
    return keys | set(
        yaml.safe_load(
            (REPO / "examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-lora-ep1.yaml").read_text()
        )
    )


def test_sft_trains_on_the_template_rl_and_eval_serve():
    assert SFT["chat_template"] == RL["chat_template"] and SFT["force_chat_template"] is True
    assert (REPO / SFT["chat_template"]).is_file()
    assert SFT["chat_template"] in (REPO / "forecaster/eval/serve.sh").read_text()
    assert SFT["model_name_or_path"] == "google/gemma-4-26B-A4B-it"


def test_sft_reads_the_columns_build_sft_writes():
    assert export_rows([]) == []
    assert SFT["conversation_field"] == "messages" and SFT["tools_field"] == "tools"
    assert SFT["dataset"] == ["data/sft/sft.jsonl"]
    assert SFT["train_on_completions_only"] is True
    assert SFT["assistant_message_template"] == "<|turn>model\n"


def test_sft_is_lora_on_one_gpu_like_the_rl_stage():
    assert SFT["use_peft"] is True and SFT["expert_parallel_size"] == 1
    assert SFT["lora_target_modules"] == RL["lora_target_modules"]
    assert (SFT["lora_r"], SFT["lora_alpha"]) == (RL["lora_r"], RL["lora_alpha"])
    assert SFT["attn_implementation"] == "sdpa" and SFT["moe_balancing"] == "none"


def test_sft_sets_only_keys_shipped_recipes_use():
    assert set(SFT) - _known_keys() == set()
    json.dumps(SFT)  # plain scalars and lists only
