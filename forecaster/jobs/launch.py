"""Launch the forecaster's SFT, RL and eval runs on Hugging Face Jobs, from the committed code of this checkout.

The Halo image runs its own Halo 1.3.0 from /workspace, so the job mounts a ``git archive`` of ``forecaster/`` and
the Gemma 4 chat template at /src (``PYTHONPATH=/src``), the data at /workspace/data and a private bucket at
/outputs. Every launch prints the job URL and its price, and refuses one that could carry total spend past the cap.
"""

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml
from huggingface_hub import HfApi, Volume, get_token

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
ACTIVE_STAGES = ("SCHEDULING", "RUNNING")
SERVER_START_MINUTES = 60  # model download and load; a server not healthy by then has failed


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
        dest_root.mkdir(parents=True, exist_ok=True)
        # Extracted beside the target and renamed, so an interrupted extraction is never reused.
        partial = Path(tempfile.mkdtemp(dir=dest_root))
        archive = subprocess.run(
            ["git", "-C", str(repo), "archive", "HEAD", *STAGED_PATHS], check=True, capture_output=True
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(partial)], input=archive, check=True)
        partial.rename(dest)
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


def _wait_for_server(url: str, pid: str | None = None) -> str:
    """Shell that polls ``url``/health for ``SERVER_START_MINUTES`` and exits 1 if it never answers, or as soon as
    the local server process ``pid`` dies."""
    health = f"python3 -c \"import urllib.request; urllib.request.urlopen('{url}/health')\" 2>/dev/null"
    alive = f'kill -0 "{pid}" 2>/dev/null || {{ echo "vllm server exited" >&2; exit 1; }}; ' if pid else ""
    return (
        f"for _ in $(seq {SERVER_START_MINUTES * 6}); do {health} && break; {alive}sleep 10; done; "
        f'{health} || {{ echo "no healthy vllm server at {url}" >&2; exit 1; }}'
    )


def require_staged(source: str, path: str) -> None:
    """Raise unless ``path`` (repository-relative) is a file of the staged tree the job mounts at /src."""
    if not (Path(source) / path).is_file():
        raise SystemExit(f"{path} is not a committed file under {', '.join(STAGED_PATHS)}; the job could not read it")


def build_sft_plans(
    config: str, user: str, source: str, run: str, data: str | None, flavor: str | None, timeout: float | None,
    extra: list[str],
) -> list[JobPlan]:  # fmt: skip
    script = (
        f"cd /workspace && torchrun --nproc_per_node=1 scripts/training/sft.py /src/{shlex.quote(config)} "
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
    timeout: float | None, extra: list[str], lora: str | None = None,
) -> list[JobPlan]:  # fmt: skip
    """Serve ``model`` (with the LoRA adapter at ``lora`` beside it, under the run's name) and score it on ``split``."""
    if split not in SPLITS:
        raise SystemExit(f"unknown split {split!r}; expected one of {SPLITS}")
    url = "http://localhost:8000"
    served = run if lora else model
    serve_env = f"MODEL={shlex.quote(model)} SERVED_NAME={shlex.quote(served)}"
    if lora:
        serve_env += f" LORA_PATH={shlex.quote(lora)}"
    # PYTHONPATH only on run_eval: the image's own PYTHONPATH carries Halo's vLLM patches.
    script = "; ".join(
        [
            "cd /workspace || exit 1",
            f"{serve_env} bash /src/forecaster/eval/serve.sh & server=$!",
            _wait_for_server(url, pid="$server"),
            f"PYTHONPATH=/src python3 -m forecaster.eval.run_eval --model {shlex.quote(served)} --base-url {url}/v1 "
            f"--questions data/questions/{split}.jsonl --corpus data/corpus/{split}.jsonl "
            f"--out /outputs/{run} {_quote(extra)}".rstrip(),
            "status=$?",
            'kill "$server"',
            "exit $status",
        ]
    )
    return [
        JobPlan(
            name=run,
            image=VLLM_IMAGE,
            flavor=flavor or "h200",
            timeout_hours=timeout or 2.0,
            command=["bash", "-lc", script],
            env={},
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
    if "HF_USER" in model:
        raise SystemExit(f"model {model!r} is a placeholder; pass --model <hub id or /outputs/... path>")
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
        volumes=_base_volumes(user, source),
        network_group=group,
        network_alias="vllm",
    )
    url = "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
    script = "; ".join(
        [
            # The server job runs until its own timeout unless the trainer stops it, on any exit.
            """trap 'hf jobs cancel "$FORECASTER_SERVER_JOB"' EXIT""",
            "cd /workspace || exit 1",
            _wait_for_server(url),
            f"torchrun --nproc_per_node=1 -m forecaster.train.rl_entry /src/{shlex.quote(config)} "
            f"--output_dir=/outputs/{run} --model_name_or_path={shlex.quote(model)} "
            f'--rollout_server_url="{url}" {_quote(extra)}'.rstrip(),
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
    """Dollars the account's jobs have run up or committed: a finished job's running time (start to finish when the
    API keeps no durations), and an active job's timeout (its ``timeout_min`` label) when that is longer than its time
    so far, each at its flavor's hourly price."""
    total = 0.0
    for job in jobs:
        active = job.status.stage in ACTIVE_STAGES
        if job.started_at is None and not active:
            continue
        if active:
            elapsed = (now - job.started_at).total_seconds() / 3600 if job.started_at else 0.0
            hours = max(elapsed, int((job.labels or {}).get("timeout_min", 0)) / 60)
        elif job.durations is not None:
            hours = job.durations.running_secs / 3600
        else:  # cancelled while running: billed, with no durations and at times no finish time, never past its timeout
            hours = ((getattr(job, "finished_at", None) or now) - job.started_at).total_seconds() / 3600
            if "timeout_min" in (job.labels or {}):
                hours = min(hours, int(job.labels["timeout_min"]) / 60)
        total += hours * _price(prices, job.flavor)
    return total


def _price(prices: dict[str, float], flavor: str) -> float:
    if flavor not in prices:
        raise SystemExit(f"no price for flavor {flavor!r}; `hf jobs hardware` lists the priced flavors")
    return prices[flavor]


def planned_usd(plans: list[JobPlan], prices: dict[str, float]) -> float:
    return sum(p.timeout_hours * _price(prices, p.flavor) for p in plans)


def reject_over_budget(spent: float, planned: float, cap: float) -> None:
    """Refuse a launch whose jobs, run to their timeouts, would carry total spend past ``cap``."""
    if spent + planned > cap:
        raise SystemExit(
            f"refused: ${spent:.2f} spent + ${planned:.2f} if these jobs run to their timeout > ${cap:.0f} cap. "
            "Shorten --timeout, or raise the cap with --budget once the owner agrees."
        )


def get_hourly_prices(api: HfApi) -> dict[str, float]:
    per_hour = {"minute": 60, "hour": 1}
    hardware = api.list_jobs_hardware()
    unknown = {h.unit_label for h in hardware} - per_hour.keys()
    if unknown:
        raise SystemExit(f"`hf jobs hardware` prices per {unknown}; add the unit to get_hourly_prices")
    return {h.name: h.unit_cost_usd * per_hour[h.unit_label] for h in hardware}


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


def resolve_secrets(names: list[str], environ: dict[str, str], hf_token: str | None) -> dict[str, str]:
    """The secret values from this machine (``HF_TOKEN`` falls back to the logged-in token); raises on a missing one,
    since ``run_job`` would send it empty."""
    values = {n: environ.get(n) or (hf_token if n == "HF_TOKEN" else None) for n in names}
    missing = [n for n, v in values.items() if not v]
    if missing:
        raise SystemExit(f"set {', '.join(missing)} in the environment before launching")
    return values


def submit(api: HfApi, plans: list[JobPlan], prices: dict[str, float]) -> None:
    """Submit ``plans`` in order; when a later one fails, cancel the ones already running."""
    secrets = [resolve_secrets(p.secrets, dict(os.environ), get_token()) for p in plans]
    volumes = [[build_volume(api, m, s) for m, s in p.volumes.items()] for p in plans]
    submitted: list[str] = []
    try:
        for plan, plan_secrets, plan_volumes in zip(plans, secrets, volumes, strict=True):
            env = dict(plan.env)
            if plan.network_group and submitted:
                env["FORECASTER_SERVER_JOB"] = submitted[0]
            minutes = max(1, round(plan.timeout_hours * 60))
            job = api.run_job(
                image=plan.image,
                command=plan.command,
                env=env,
                secrets=plan_secrets,
                flavor=plan.flavor,
                timeout=f"{minutes}m",
                name=plan.name,
                labels={**plan.labels, "timeout_min": str(minutes)},  # label values allow no dot
                volumes=plan_volumes,
                network_group=plan.network_group,
                network_aliases=[plan.network_alias] if plan.network_alias else None,
            )
            submitted.append(job.id)
            sys.stdout.write(f"{plan.name}: {job.url}  ({plan.flavor}, ${prices[plan.flavor]:.2f}/hour)\n")
    except BaseException:
        for job_id in submitted:
            api.cancel_job(job_id=job_id)
        raise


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
    parser.add_argument("--lora", help="eval only: a LoRA adapter (/outputs/... path) served beside the target model")
    parser.add_argument("--budget", type=float, default=BUDGET_USD, help="total HF Jobs spend cap, in USD")
    parser.add_argument("--dry-run", action="store_true", help="print the plans and their price; submit nothing")
    args, extra = parser.parse_known_args(argv)
    if args.kind == "eval" and args.split is None:
        parser.error("eval needs a split")
    if args.kind != "eval" and args.split is not None:
        parser.error(f"unexpected argument {args.split!r}; Halo options take the --key=value form")
    if args.model and args.kind != "rl":
        parser.error("--model is for rl; eval takes the model as its first argument")
    if args.lora and args.kind != "eval":
        parser.error("--lora is for eval")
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
    if args.kind != "eval":
        require_staged(str(source), args.target)
    if args.kind == "sft":
        plans = build_sft_plans(config=args.target, **common)
    elif args.kind == "eval":
        plans = build_eval_plans(model=args.target, split=args.split, lora=args.lora, **common)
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
