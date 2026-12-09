import os
import subprocess
from pathlib import Path

import pytest

REPRODUCE = Path(__file__).parents[2] / "eval" / "reproduce.sh"


def _dry_run(*args, **env) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(REPRODUCE), *args],
        env={"PATH": os.environ["PATH"], "DRY_RUN": "1", **env},
        capture_output=True,
        text=True,
        check=False,
    )


def test_reproduce_fetches_serves_and_scores_the_same_model():
    result = _dry_run("--no-thinking", DATA_REPO="someone/forecaster-data", SPLIT="val")
    fetch, serve, score = result.stdout.splitlines()
    assert fetch.endswith("someone/forecaster-data /tmp/forecaster-data") and "snapshot_download" in fetch
    assert serve.startswith("vllm serve google/gemma-4-26B-A4B-it ")
    argv = score.split()
    assert argv[:3] == ["python3", "-m", "forecaster.eval.run_eval"]
    assert argv[argv.index("--model") + 1] == "google/gemma-4-26B-A4B-it"
    assert argv[argv.index("--questions") + 1] == "/tmp/forecaster-data/questions/val.jsonl"
    assert argv[argv.index("--corpus") + 1] == "/tmp/forecaster-data/corpus/val.jsonl"
    assert argv[argv.index("--seeds") + 1 : argv.index("--out")] == ["0", "1", "2"]
    assert argv[-1] == "--no-thinking"


def test_reproduce_scores_an_adapter_under_its_served_name_from_local_data():
    result = _dry_run(DATA="/data", LORA_PATH="someone/adapter", SERVED_NAME="forecaster-rl", MODEL="someone/sft")
    serve, score = result.stdout.splitlines()
    assert "--lora-modules forecaster-rl=someone/adapter" in serve and serve.startswith("vllm serve someone/sft ")
    assert "--model forecaster-rl " in score and "--questions /data/questions/test.jsonl" in score


def test_reproduce_refuses_to_run_without_data():
    result = _dry_run()
    assert result.returncode != 0 and "DATA_REPO" in result.stderr


@pytest.mark.parametrize("word", ["pip install", "HF_TOKEN", "upload"])
def test_reproduce_installs_and_uploads_nothing(word):
    assert word not in REPRODUCE.read_text()
