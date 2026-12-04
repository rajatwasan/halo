import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from forecaster.jobs import launch

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
PRICES = {"h200": 5.0, "h200x2": 10.0, "cpu-basic": 0.01}


def _job(flavor, stage, started_min_ago=None, running_min=None, timeout_h=None):
    return SimpleNamespace(
        flavor=flavor,
        status=SimpleNamespace(stage=stage),
        started_at=NOW - timedelta(minutes=started_min_ago) if started_min_ago is not None else None,
        durations=SimpleNamespace(running_secs=60 * running_min) if running_min is not None else None,
        labels={"timeout_min": str(round(60 * timeout_h))} if timeout_h is not None else {},
    )


def test_spent_counts_finished_time_and_commits_active_jobs_to_their_timeout():
    jobs = [
        _job("h200", "COMPLETED", started_min_ago=60, running_min=30),  # 30 min at $5/h
        _job("h200x2", "RUNNING", started_min_ago=6, timeout_h=2),  # committed to 2 h at $10/h
        _job("h200", "RUNNING", started_min_ago=90),  # no label: its 1.5 h so far
        _job("h200", "SCHEDULING", timeout_h=1),  # not started, already committed
        _job("h200", "CANCELED"),  # never started
    ]
    assert launch.spent_usd(jobs, PRICES, NOW) == pytest.approx(2.5 + 20.0 + 7.5 + 5.0)


def test_spent_refuses_unknown_flavor():
    with pytest.raises(SystemExit, match="a100"):
        launch.spent_usd([_job("a100", "COMPLETED", 10, 5)], PRICES, NOW)


def test_budget_refuses_a_launch_whose_timeout_could_cross_the_cap():
    with pytest.raises(SystemExit, match="150"):
        launch.reject_over_budget(spent=140.0, planned=12.0, cap=150.0)
    launch.reject_over_budget(spent=140.0, planned=10.0, cap=150.0)


def _plan(kind, **kw):
    defaults = {
        "user": "me",
        "source": "/stage/src-abc",
        "run": f"{kind}-abc1234",
        "data": None,
        "flavor": None,
        "timeout": None,
        "extra": [],
    }
    defaults.update(kw)
    if kind == "sft":
        return launch.build_sft_plans(config="forecaster/configs/sft.yaml", **defaults)
    if kind == "eval":
        defaults.setdefault("split", "test")
        return launch.build_eval_plans(model="google/gemma-4-26B-A4B-it", **defaults)
    defaults.setdefault("model", "google/gemma-4-26B-A4B-it")
    return launch.build_rl_plans(config="forecaster/configs/rl.yaml", **defaults)


def test_sft_plan_runs_committed_code_on_the_training_image():
    (plan,) = _plan("sft")
    assert plan.image == launch.TRAIN_IMAGE
    assert plan.flavor == "h200"
    assert plan.env["PYTHONPATH"] == "/src"
    script = plan.command[-1]
    assert "scripts/training/sft.py /src/forecaster/configs/sft.yaml" in script
    assert "--output_dir=/outputs/sft-abc1234" in script
    assert plan.secrets == ["HF_TOKEN"]
    mounts = plan.volumes
    assert mounts["/src"] == "/stage/src-abc"
    assert mounts["/outputs"] == "hf://buckets/me/forecaster-runs"
    assert mounts["/workspace/data/sft"] == "hf://datasets/me/forecaster-sft-trajectories"


def test_local_data_dir_replaces_the_hub_datasets():
    (plan,) = _plan("sft", data="/tmp/smoke-data")
    mounts = plan.volumes
    assert mounts["/workspace/data"] == "/tmp/smoke-data"
    assert not any(m.startswith("/workspace/data/") for m in mounts)


def test_extra_args_reach_halo_shell_quoted():
    (plan,) = _plan("sft", extra=["--max_steps=5", "--run_name=a b"])
    assert "--max_steps=5 '--run_name=a b'" in plan.command[-1]


def test_eval_plan_serves_and_scores_one_split_on_the_vllm_image():
    (plan,) = _plan("eval", extra=["--seeds", "0"])
    assert plan.image == launch.VLLM_IMAGE
    script = plan.command[-1]
    assert "bash /src/forecaster/eval/serve.sh" in script
    assert "--questions data/questions/test.jsonl --corpus data/corpus/test.jsonl" in script
    assert "--model google/gemma-4-26B-A4B-it" in script
    assert "--out /outputs/eval-abc1234 --seeds 0;" in script
    # The image's own PYTHONPATH carries Halo's vLLM patches; only run_eval gets /src.
    assert "PYTHONPATH" not in plan.env
    assert "PYTHONPATH=/src python3 -m forecaster.eval.run_eval" in script
    mounts = plan.volumes
    assert mounts["/workspace/data/questions"] == "hf://datasets/me/forecaster-questions"
    assert mounts["/workspace/data/corpus"] == "hf://datasets/me/forecaster-corpus"


def test_eval_refuses_an_unknown_split():
    with pytest.raises(SystemExit, match="split"):
        _plan("eval", split="dev")


def test_rl_plans_pair_a_server_and_a_trainer_in_one_network_group():
    server, trainer = _plan("rl")
    assert server.image == launch.VLLM_IMAGE and trainer.image == launch.TRAIN_IMAGE
    assert server.network_group == trainer.network_group == "forecaster-rl-abc1234"
    assert server.network_alias == "vllm" and trainer.network_alias is None
    for flag in ("--weight-transfer-config", "--return-tokens-as-token-ids", "processed_logprobs"):
        assert flag in server.command[-1]
    assert server.env["VLLM_SERVER_DEV_MODE"] == "1"
    t = trainer.command[-1]
    assert "-m forecaster.train.rl_entry /src/forecaster/configs/rl.yaml" in t
    assert '--rollout_server_url="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"' in t
    assert "--model_name_or_path=google/gemma-4-26B-A4B-it" in t
    assert set(trainer.secrets) == {"HF_TOKEN", "WHITECIRCLE_API_KEY"}
    # Both ends speak NCCL over TCP between the two jobs.
    for p in (server, trainer):
        assert p.env["NCCL_NET"] == "Socket" and p.env["NCCL_IB_DISABLE"] == "1"


def test_plan_cost_is_price_times_timeout():
    server, trainer = _plan("rl", timeout=0.5)
    assert launch.planned_usd([server, trainer], PRICES) == pytest.approx(2 * 0.5 * 5.0)


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "forecaster").mkdir(parents=True)
    (r / "forecaster" / "a.py").write_text("x = 1\n")
    (r / "jinja-templates" / "gemma4").mkdir(parents=True)
    (r / "jinja-templates" / "gemma4" / "t.jinja").write_text("t")
    (r / "halo").mkdir()
    (r / "halo" / "big.py").write_text("y = 2\n")
    _git(r, "init", "-q")
    _git(r, "add", ".")
    _git(r, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    return r


def test_stage_source_holds_only_the_committed_forecaster_and_template(repo, tmp_path):
    path, sha = launch.stage_source(repo, tmp_path / "stage")
    assert (path / "forecaster" / "a.py").read_text() == "x = 1\n"
    assert (path / "jinja-templates" / "gemma4" / "t.jinja").exists()
    assert not (path / "halo").exists()
    assert path.name == f"src-{sha}"


def test_stage_source_refuses_uncommitted_forecaster_changes(repo, tmp_path):
    (repo / "forecaster" / "a.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="commit"):
        launch.stage_source(repo, tmp_path / "stage")


def test_launchers_are_thin_shells_over_the_module():
    jobs = Path(launch.__file__).parent
    for kind in ("sft", "rl", "eval"):
        text = (jobs / f"{kind}.sh").read_text()
        assert f"launch_job {kind}" in text
        assert "common.sh" in text


def test_cli_passes_unknown_arguments_through_in_order():
    args, extra = launch.parse_args(["eval", "google/gemma", "test", "--timeout", "0.25", "--seeds", "0", "1"])
    assert (args.target, args.split, args.timeout) == ("google/gemma", "test", 0.25)
    assert extra == ["--seeds", "0", "1"]
    args, extra = launch.parse_args(["sft", "c.yaml", "--max_steps=5", "--model_name_or_path=x", "--data", "/d"])
    assert args.data == "/d" and args.model is None
    assert extra == ["--max_steps=5", "--model_name_or_path=x"]


def test_hub_volumes_parse_bucket_subfolders_and_only_outputs_is_writable():
    data = launch.build_volume(None, "/workspace/data", "hf://buckets/me/forecaster-runs/smoke-data")
    assert (data.type, data.source, data.path, data.read_only) == ("bucket", "me/forecaster-runs", "smoke-data", True)
    out = launch.build_volume(None, "/outputs", "hf://buckets/me/forecaster-runs")
    assert (out.source, out.path, out.read_only) == ("me/forecaster-runs", None, False)
    ds = launch.build_volume(None, "/workspace/data/sft", "hf://datasets/me/forecaster-sft-trajectories")
    assert (ds.type, ds.source, ds.read_only) == ("dataset", "me/forecaster-sft-trajectories", True)


def test_eval_serves_a_lora_adapter_under_the_run_name():
    (plan,) = _plan("eval", lora="/outputs/sft-x/checkpoint-50")
    script = plan.command[-1]
    assert "LORA_PATH=/outputs/sft-x/checkpoint-50" in script
    assert "MODEL=google/gemma-4-26B-A4B-it SERVED_NAME=eval-abc1234" in script
    assert "--model eval-abc1234 " in script


def _run(script, timeout=20):
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=timeout)


def test_server_wait_gives_up_when_the_local_server_dies():
    script = (
        "true & server=$!; wait; " + launch._wait_for_server("http://127.0.0.1:9", pid="$server") + "; echo ran-on"
    )
    result = _run(script)
    assert result.returncode == 1 and "ran-on" not in result.stdout
    assert "vllm server exited" in result.stderr


def test_server_wait_gives_up_after_its_deadline(monkeypatch):
    monkeypatch.setattr(launch, "SERVER_START_MINUTES", 0)
    result = _run(launch._wait_for_server("http://127.0.0.1:9") + "; echo ran-on")
    assert result.returncode == 1 and "no healthy vllm server" in result.stderr


def test_rl_trainer_cancels_the_server_on_any_exit():
    _, trainer = _plan("rl")
    assert trainer.command[-1].startswith("""trap 'hf jobs cancel "$FORECASTER_SERVER_JOB"' EXIT;""")


def test_rl_refuses_the_placeholder_model():
    with pytest.raises(SystemExit, match="placeholder"):
        _plan("rl", model="HF_USER/gemma4-forecaster-sft")


def test_secrets_are_resolved_locally_and_a_missing_one_refuses():
    assert launch.resolve_secrets(["HF_TOKEN"], {}, "hf_logged_in") == {"HF_TOKEN": "hf_logged_in"}
    assert launch.resolve_secrets(["WHITECIRCLE_API_KEY"], {"WHITECIRCLE_API_KEY": "wc"}, None) == {
        "WHITECIRCLE_API_KEY": "wc"
    }
    with pytest.raises(SystemExit, match="WHITECIRCLE_API_KEY"):
        launch.resolve_secrets(["HF_TOKEN", "WHITECIRCLE_API_KEY"], {}, "hf_x")


class _FakeApi:
    def __init__(self, fail_on=None):
        self.fail_on, self.calls, self.cancelled = fail_on, [], []

    def run_job(self, **kw):
        # The Hub refuses any label value outside this pattern.
        assert all(re.fullmatch(r"[a-zA-Z0-9_-]*", v) for v in kw["labels"].values()), kw["labels"]
        self.calls.append(kw)
        if len(self.calls) == self.fail_on:
            raise RuntimeError("submission refused")
        return SimpleNamespace(id=f"job{len(self.calls)}", url=f"https://hf/job{len(self.calls)}")

    def cancel_job(self, job_id):
        self.cancelled.append(job_id)


def _hub_only(plans):
    for p in plans:
        p.volumes = {m: s for m, s in p.volumes.items() if s.startswith("hf://")}
    return plans


def test_submit_sends_secret_values_and_hands_the_server_id_to_the_trainer(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc_x")
    api = _FakeApi()
    launch.submit(api, _hub_only(_plan("rl", timeout=0.5)), PRICES)
    server, trainer = api.calls
    assert all(v for call in api.calls for v in call["secrets"].values())
    assert trainer["env"]["FORECASTER_SERVER_JOB"] == "job1"
    assert server["timeout"] == "30m" and trainer["labels"]["timeout_min"] == "30"


def test_submit_cancels_the_server_when_the_trainer_is_refused(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc_x")
    api = _FakeApi(fail_on=2)
    with pytest.raises(RuntimeError):
        launch.submit(api, _hub_only(_plan("rl")), PRICES)
    assert api.cancelled == ["job1"]


def test_spent_charges_a_job_cancelled_while_running_from_start_to_finish():
    now = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    cancelled = _job("h200", "CANCELED", started_min_ago=60)
    cancelled.finished_at = now - timedelta(minutes=30)
    unfinished = _job("h200", "CANCELED", started_min_ago=12)
    unfinished.finished_at = None
    assert launch.spent_usd([cancelled], {"h200": 5.0}, now) == pytest.approx(2.5)
    assert launch.spent_usd([unfinished], {"h200": 5.0}, now) == pytest.approx(1.0)
    capped = _job("h200", "CANCELED", started_min_ago=600, timeout_h=0.75)
    capped.finished_at = None
    assert launch.spent_usd([capped], {"h200": 5.0}, now) == pytest.approx(3.75)
