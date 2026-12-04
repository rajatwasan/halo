"""Launch the forecaster's SFT, RL and eval runs on Hugging Face Jobs, from the committed code of this checkout.

The Halo image runs its own Halo 1.3.0 from /workspace, so the job mounts a ``git archive`` of ``forecaster/`` and
the Gemma 4 chat template at /src (``PYTHONPATH=/src``), the data at /workspace/data and a private bucket at
/outputs. Every launch prints the job URL and its price, and refuses one that could carry total spend past the cap.
"""

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml
from huggingface_hub import HfApi, Volume

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
RUNS_BUCKET = "forecaster-runs"
BUDGET_USD = 150.0
SPLITS = ("train", "val", "test", "fresh")
STAGED_PATHS = ("forecaster", "jinja-templates/gemma4")
DATASETS = {
    "questions": "forecaster-questions",
    "corpus": "forecaster-corpus",
    "sft": "forecaster-sft-trajectories",
}
# vLLM server flags the trainer's weight push and token-level log-probs need (examples/grpo/environmental/gemma4).
RL_SERVER_FLAGS = (
    "--weight-transfer-config",
    '{"backend":"nccl"}',
    "--return-tokens-as-token-ids",
    "--logprobs-mode",
    "processed_logprobs",
)
# Server and trainer are two machines in one network group: NCCL's weight push goes over TCP.
NCCL_SOCKET_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket"}
WAIT_FOR_SERVER = (
    "until python3 -c \"import urllib.request; urllib.request.urlopen('{url}/health')\" 2>/dev/null; do sleep 10; done"
)


@dataclass
class JobPlan:
    name: str
    image: str
    flavor: str
    timeout_hours: float
    command: list[str]
    env: dict[str, str]
    secrets: list[str]
    volumes: dict[str, str]  # mount path -> local directory or hf://<type>/<source>
    network_group: str | None = None
    network_alias: str | None = None
    labels: dict[str, str] = field(default_factory=dict)


def stage_source(repo: Path, dest_root: Path) -> tuple[Path, str]:
    """Extract the committed ``STAGED_PATHS`` of ``repo``'s HEAD into ``dest_root/src-<sha>``; returns it and the sha.

    Raises when those paths hold uncommitted changes, since the job would silently run other code than the checkout.
    """
    dirty = _git(repo, "status", "--porcelain", "--", *STAGED_PATHS)
    if dirty:
        raise SystemExit(f"commit or stash these changes first; the job runs HEAD:\n{dirty}")
    sha = _git(repo, "rev-parse", "--short=12", "HEAD")
    dest = dest_root / f"src-{sha}"
    if not dest.exists():
        dest.mkdir(parents=True)
        archive = subprocess.run(
            ["git", "-C", str(repo), "archive", "HEAD", *STAGED_PATHS], check=True, capture_output=True
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
    return dest, sha


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _data_volumes(user: str, data: str | None, names: tuple[str, ...]) -> dict[str, str]:
    if data is not None:
        return {"/workspace/data": data}
    return {f"/workspace/data/{n}": f"hf://datasets/{user}/{DATASETS[n]}" for n in names}


def _base_volumes(user: str, source: str) -> dict[str, str]:
    return {"/src": source, "/outputs": f"hf://buckets/{user}/{RUNS_BUCKET}"}


def _quote(args: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in args)


def build_sft_plans(
    config: str, user: str, source: str, run: str, data: str | None, flavor: str | None, timeout: float | None,
    extra: list[str],
) -> list[JobPlan]:  # fmt: skip
    script = (
        f"cd /workspace && torchrun --nproc_per_node=1 scripts/training/sft.py /src/{config} "
        f"--output_dir=/outputs/{run} {_quote(extra)}"
    )
    return [
        JobPlan(
            name=run,
            image=TRAIN_IMAGE,
            flavor=flavor or "h200",
            timeout_hours=timeout or 4.0,
            command=["bash", "-lc", script.rstrip()],
            env={"PYTHONPATH": "/src", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            secrets=["HF_TOKEN"],
            volumes={**_base_volumes(user, source), **_data_volumes(user, data, ("sft",))},
        )
    ]


def build_eval_plans(
    model: str, split: str, user: str, source: str, run: str, data: str | None, flavor: str | None,
    timeout: float | None, extra: list[str],
) -> list[JobPlan]:  # fmt: skip
    if split not in SPLITS:
        raise SystemExit(f"unknown split {split!r}; expected one of {SPLITS}")
    url = "http://localhost:8000"
    script = " && ".join(
        [
            "cd /workspace",
            f"(MODEL={shlex.quote(model)} bash /src/forecaster/eval/serve.sh &)",
            WAIT_FOR_SERVER.format(url=url),
            f"python3 -m forecaster.eval.run_eval --model {shlex.quote(model)} --base-url {url}/v1 "
            f"--questions data/questions/{split}.jsonl --corpus data/corpus/{split}.jsonl "
            f"--out /outputs/{run} {_quote(extra)}".rstrip(),
        ]
    )
    return [
        JobPlan(
            name=run,
            image=VLLM_IMAGE,
            flavor=flavor or "h200",
            timeout_hours=timeout or 2.0,
            command=["bash", "-lc", script],
            env={"PYTHONPATH": "/src"},
            secrets=["HF_TOKEN"],
            volumes={**_base_volumes(user, source), **_data_volumes(user, data, ("questions", "corpus"))},
        )
    ]


def build_rl_plans(
    config: str, model: str, user: str, source: str, run: str, data: str | None, flavor: str | None,
    timeout: float | None, extra: list[str],
) -> list[JobPlan]:  # fmt: skip
    """The vLLM rollout server and the trainer, one GPU each, as two jobs in one network group.

    The trainer cancels the server when it exits; ``FORECASTER_SERVER_JOB`` is set at submission.
    """
    group = f"forecaster-{run}"[:46]
    hours = timeout or 8.0
    server = JobPlan(
        name=f"{run}-vllm",
        image=VLLM_IMAGE,
        flavor=flavor or "h200",
        timeout_hours=hours,
        command=[
            "bash",
            "-lc",
            f"MODEL={shlex.quote(model)} bash /src/forecaster/eval/serve.sh {_quote(list(RL_SERVER_FLAGS))}",
        ],
        env={"VLLM_SERVER_DEV_MODE": "1", **NCCL_SOCKET_ENV},
        secrets=["HF_TOKEN"],
        volumes={"/src": source},
        network_group=group,
        network_alias="vllm",
    )
    url = "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
    script = "; ".join(
        [
            "cd /workspace",
            WAIT_FOR_SERVER.format(url=url),
            f"torchrun --nproc_per_node=1 -m forecaster.train.rl_entry /src/{config} --output_dir=/outputs/{run} "
            f'--model_name_or_path={model} --rollout_server_url="{url}" {_quote(extra)}'.rstrip(),
            "status=$?",
            'hf jobs cancel "$FORECASTER_SERVER_JOB"',
            "exit $status",
        ]
    )
    trainer = JobPlan(
        name=run,
        image=TRAIN_IMAGE,
        flavor=flavor or "h200",
        timeout_hours=hours,
        command=["bash", "-lc", script],
        env={
            "PYTHONPATH": "/src",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
            **NCCL_SOCKET_ENV,
        },
        secrets=["HF_TOKEN", "WHITECIRCLE_API_KEY"],
        volumes={**_base_volumes(user, source), **_data_volumes(user, data, ("questions", "corpus"))},
        network_group=group,
    )
    return [server, trainer]


def spent_usd(jobs, prices: dict[str, float], now: datetime) -> float:
    """Dollars the account's jobs have run up: each started job's running time at its flavor's hourly price."""
    total = 0.0
    for job in jobs:
        if job.started_at is None:
            continue
        if job.flavor not in prices:
            raise SystemExit(f"no price for flavor {job.flavor!r}; `hf jobs hardware` lists the priced flavors")
        hours = ((job.finished_at or now) - job.started_at).total_seconds() / 3600
        total += hours * prices[job.flavor]
    return total


def planned_usd(plans: list[JobPlan], prices: dict[str, float]) -> float:
    return sum(p.timeout_hours * prices[p.flavor] for p in plans)


def reject_over_budget(spent: float, planned: float, cap: float) -> None:
    """Refuse a launch whose jobs, run to their timeouts, would carry total spend past ``cap``."""
    if spent + planned > cap:
        raise SystemExit(
            f"refused: ${spent:.2f} spent + ${planned:.2f} if these jobs run to their timeout > ${cap:.0f} cap. "
            "Shorten --timeout, or raise the cap with --budget once the owner agrees."
        )


def get_hourly_prices(api: HfApi) -> dict[str, float]:
    per_unit = {"minute": 60, "hour": 1}
    return {h.name: h.unit_cost_usd * per_unit[h.unit_label] for h in api.list_jobs_hardware()}


def build_volume(api: HfApi | None, mount: str, source: str) -> Volume:
    """A job volume: a local directory is synced to the private jobs-artifacts bucket; ``hf://<type>s/<repo>[/<sub>]``
    mounts a Hub repo or a bucket (sub)folder. Only /outputs is writable."""
    if not source.startswith("hf://"):
        return api.sync_job_volume(source, mount)
    kind, rest = source.removeprefix("hf://").split("/", 1)
    owner, name, *sub = rest.split("/", 2)
    return Volume(
        type=kind.removesuffix("s"),
        source=f"{owner}/{name}",
        path=sub[0] if sub else None,
        mount_path=mount,
        read_only=mount != "/outputs",
    )


def ensure_private_bucket(api: HfApi, user: str) -> None:
    bucket = f"{user}/{RUNS_BUCKET}"
    api.create_bucket(bucket_id=bucket, exist_ok=True, private=True)
    if not api.bucket_info(bucket_id=bucket).private:
        raise SystemExit(f"bucket {bucket} is public; make it private before any run writes to it")


def submit(api: HfApi, plans: list[JobPlan], prices: dict[str, float]) -> None:
    server_job = None
    for plan in plans:
        env = dict(plan.env)
        if server_job is not None:
            env["FORECASTER_SERVER_JOB"] = server_job
        job = api.run_job(
            image=plan.image,
            command=plan.command,
            env=env,
            secrets=dict.fromkeys(plan.secrets),
            flavor=plan.flavor,
            timeout=f"{int(plan.timeout_hours * 60)}m",
            name=plan.name,
            labels=plan.labels,
            volumes=[build_volume(api, m, s) for m, s in plan.volumes.items()],
            network_group=plan.network_group,
            network_aliases=[plan.network_alias] if plan.network_alias else None,
        )
        if plan.network_alias == "vllm":
            server_job = job.id
        sys.stdout.write(f"{plan.name}: {job.url}  ({plan.flavor}, ${prices[plan.flavor]:.2f}/hour)\n")


def parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """The launcher's own options, and every other argument in order, for Halo (sft, rl) or run_eval (eval)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument("kind", choices=("sft", "rl", "eval"))
    parser.add_argument("target", help="sft/rl: config path in the repo; eval: model id or /outputs/... path")
    parser.add_argument("split", nargs="?", help="eval only: the question split")
    parser.add_argument("--flavor", help="HF Jobs flavor (default h200)")
    parser.add_argument("--timeout", type=float, help="hours; the budget check prices the full timeout")
    parser.add_argument(
        "--data",
        help="a local directory or hf://buckets/<user>/<bucket>/<folder> holding questions/ corpus/ sft/, in place of "
        "the Hub datasets",
    )
    parser.add_argument("--model", help="rl only: the model to train and serve (default: the config's)")
    parser.add_argument("--budget", type=float, default=BUDGET_USD, help="total HF Jobs spend cap, in USD")
    parser.add_argument("--dry-run", action="store_true", help="print the plans and their price; submit nothing")
    args, extra = parser.parse_known_args(argv)
    if args.kind == "eval" and args.split is None:
        parser.error("eval needs a split")
    if args.kind != "eval" and args.split is not None:
        parser.error(f"unexpected argument {args.split!r}")
    return args, extra


def main(argv: list[str] | None = None) -> None:
    args, extra = parse_args(argv)

    repo = Path(__file__).resolve().parents[2]
    api = HfApi()
    user = api.whoami()["name"]
    source, sha = stage_source(repo, Path.home() / ".cache" / "forecaster-jobs")
    run = f"{args.kind}-{sha[:7]}-{datetime.now(UTC):%m%d%H%M}"
    common = {
        "user": user,
        "source": str(source),
        "run": run,
        "data": args.data,
        "flavor": args.flavor,
        "timeout": args.timeout,
        "extra": extra,
    }
    if args.kind == "sft":
        plans = build_sft_plans(config=args.target, **common)
    elif args.kind == "eval":
        plans = build_eval_plans(model=args.target, split=args.split, **common)
    else:
        model = args.model or yaml.safe_load((repo / args.target).read_text())["model_name_or_path"]
        plans = build_rl_plans(config=args.target, model=model, **common)
    for plan in plans:
        plan.labels = {"forecaster": args.kind, "commit": sha}

    prices = get_hourly_prices(api)
    spent = spent_usd(api.list_jobs(), prices, datetime.now(UTC))
    planned = planned_usd(plans, prices)
    sys.stdout.write(f"spent so far ${spent:.2f}; this launch at most ${planned:.2f}; cap ${args.budget:.0f}\n")
    if args.dry_run:
        for plan in plans:
            sys.stdout.write(f"{plan}\n")
        return
    reject_over_budget(spent, planned, args.budget)
    ensure_private_bucket(api, user)
    submit(api, plans, prices)


if __name__ == "__main__":
    main()
