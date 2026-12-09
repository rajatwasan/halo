import os
import subprocess
from pathlib import Path

SERVE = Path(__file__).parents[2] / "eval" / "serve.sh"


def _dry_run(**env) -> list[str]:
    result = subprocess.run(
        ["bash", str(SERVE)],
        env={"PATH": os.environ["PATH"], "DRY_RUN": "1", **env},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.split()


def test_serve_base_model_with_the_training_parsers_and_template():
    argv = _dry_run()
    assert argv[:3] == ["vllm", "serve", "google/gemma-4-26B-A4B-it"]
    for flag, value in [
        ("--tool-call-parser", "gemma4"),
        ("--reasoning-parser", "gemma4"),
        ("--moe-backend", "triton"),
        ("--port", "8000"),
        ("--served-model-name", "google/gemma-4-26B-A4B-it"),
    ]:
        assert argv[argv.index(flag) + 1] == value
    assert "--enable-auto-tool-choice" in argv
    assert argv[argv.index("--chat-template") + 1].endswith("jinja-templates/gemma4/gemma4-reasoning-effort.jinja")
    assert "--enable-lora" not in argv


def test_serve_lora_adapter_under_its_own_name():
    argv = _dry_run(LORA_PATH="/ckpt/adapter", SERVED_NAME="gemma4-forecaster-sft", PORT="8100")
    assert "--enable-lora" in argv
    assert argv[argv.index("--lora-modules") + 1] == "gemma4-forecaster-sft=/ckpt/adapter"
    # The published adapter stacks the SFT and RL factors, rank 64 each.
    assert argv[argv.index("--max-lora-rank") + 1] == "128"
    assert argv[argv.index("--port") + 1] == "8100"
    assert "--served-model-name" not in argv


def test_serve_appends_extra_flags_for_the_rl_rollout_server():
    result = subprocess.run(
        ["bash", str(SERVE), "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs"],
        env={"PATH": os.environ["PATH"], "DRY_RUN": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    argv = result.stdout.split()
    assert argv[-3:] == ["--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs"]
