# HF Jobs launchers

One line per run, from the repository root, on a machine with `huggingface_hub>=1.8` and PyYAML
(`pip install -r forecaster/requirements-data.txt`) and a token with `job.write` (`HF_TOKEN`, or `hf auth login`):

```bash
bash forecaster/jobs/sft.sh forecaster/configs/sft-gemma4-forecaster.yaml
bash forecaster/jobs/rl.sh forecaster/configs/rl-gemma4-forecaster.yaml
bash forecaster/jobs/eval.sh google/gemma-4-26B-A4B-it test --seeds 0 1 2
```

Each prints the job URL and the flavor's price per hour. Options: `--flavor` (default `h200`), `--timeout` in hours
(defaults: SFT 4, RL 8, eval 2), `--data` (below), `--model` (RL: train and serve another model than the config's),
`--budget` and `--dry-run`. Any other argument goes to Halo for SFT and RL (`--max_steps=10`) and to
`forecaster.eval.run_eval` for eval (`--seeds 0`, `--no-search`).

## How our code gets into the container

The Halo image runs the Halo 1.3.0 it holds at `/workspace`, not a checkout. The launcher runs `git archive HEAD` of
`forecaster/` and `jinja-templates/gemma4/` (about 0.5 MB), and the job mounts that read-only at `/src` with
`PYTHONPATH=/src`. `hf` syncs the directory to the account's private `jobs-artifacts` bucket first. The job runs from
`/workspace`, so Halo's `scripts/` and `jinja-templates/` resolve as in a checkout, and the Halo it imports is the
image's 1.3.0, which our checkout does not change.

- The launcher refuses uncommitted changes under those paths, because the job would run other code than the
  checkout. Each job carries the commit as its `commit` label.
- Cloning the private repo in the job, or `pip install git+<private repo>`, would need a GitHub token as a job
  secret. The mount needs only the HF token the job already has, and a judge rerunning from the public fork needs
  the same, nothing more.
- Proof: job `6b129dd8dccc34da944d0b3f` (1× H200, 106 s) ran `python -c "import forecaster, halo"`, imported
  `forecaster.train.rl_entry` (which imports Halo's environmental GRPO script), found `whitecircle` and read
  `jinja-templates/gemma4/gemma4-reasoning-effort.jinja`.

Mounts in every job:

| Path | What |
|---|---|
| `/src` | the committed `forecaster/` and the Gemma 4 chat template |
| `/workspace/data/{questions,corpus,sft}` | the private Hub datasets `<user>/forecaster-questions`, `-corpus`, `-sft-trajectories`; `--data <dir or hf://buckets/...>` mounts one folder holding all three instead |
| `/outputs` | the private bucket `<user>/forecaster-runs` (created private on the first launch, refused if public); each run writes to `/outputs/<kind>-<commit>-<MMDDHHMM>` |

RL runs as two jobs in one network group: the vLLM server (`halo:vllm-0.32.0-1.3.0`, `serve.sh` with the
weight-transfer flags) and the trainer (`halo:hopper-1.3.0`, `forecaster.train.rl_entry`), with NCCL over TCP
between them. The trainer waits for the server's `/health` and cancels the server job when it exits.

HF Jobs replaces the vLLM image's `vllm serve` entrypoint with the job command and keeps the image's
`PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat`, which loads Halo's engine patches. Neither server plan sets
`PYTHONPATH`; the eval client sets `PYTHONPATH=/src` on its own command line only. Job `6b12a463dccc34da944d2a83`
checked both on `cpu-basic`.

## Budget

HF credits are **$150**, a hard stop unless the owner raises it. Before submitting, the launcher sums the account's
spend so far (every started job's running time at its flavor's price from `hf jobs hardware`) and refuses a launch
whose jobs, run to their full `--timeout`, could carry the total past `--budget` (default 150).

| Job | Flavor | Hours | $ | Purpose |
|---|---|---|---|---|
| `6b129dd8dccc34da944d0b3f` | h200 | 0.03 | 0.15 | container-code proof: `import forecaster, halo` |
| `6b129f945f905d9800550f04` | cpu-xl | 0.02 | 0.02 | `halo run create-whitecircle-policies` and a first White Circle probe |
| `6b12a463dccc34da944d2a83` | cpu-basic | 0.00 | 0.00 | the vLLM image's entrypoint and `PYTHONPATH` under HF Jobs |
