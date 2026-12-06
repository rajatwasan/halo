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

## Smoke tests

All three launchers ran end to end on one H200 each (two for RL), from commit `7e1b81e`:

```bash
D=hf://buckets/rawace/forecaster-runs/smoke-data-v3
bash forecaster/jobs/sft.sh forecaster/configs/sft-gemma4-forecaster.yaml --data $D --timeout 0.5 \
  --gradient_accumulation_steps=1 --num_train_epochs=1 --eval_strategy=no --warmup_steps=0
bash forecaster/jobs/eval.sh google/gemma-4-26B-A4B-it test --data $D --timeout 0.5 --seeds 0
bash forecaster/jobs/rl.sh forecaster/configs/rl-gemma4-forecaster.yaml --model google/gemma-4-26B-A4B-it \
  --data $D --timeout 0.75 --gradient_accumulation_steps=8 --max_steps=10 --warmup_steps=0
```

| Smoke | Jobs | Wall time | $ | Result |
|---|---|---|---|---|
| SFT, 20 examples | `6b12ae6f5f905d98005550e9` | 3.0 min | 0.25 | 14 steps, train loss 1.287; LoRA adapter at `sft-7e1b81e-12041213/checkpoint-14` in the runs bucket |
| Eval, 10 test questions, base Gemma 4 | `6b12b20edccc34da944d64e1` | 14.9 min | 1.24 | 10 of 10 answered; Brier 0.217 (market 0.126), log loss 0.81, 4.2 tool calls a question |
| RL, 10 steps from the base model | trainer `6b12b0555f905d98005557a7`, server `6b12b055dccc34da944d5dd0` | 13.1 min each | 2.18 | 10 steps in 355 s of training; weights pushed to the server over NCCL between the two jobs; the trainer cancelled the server on exit |

Findings for the real runs:

- Eval has no per-turn token cap. One base-model turn generated until the client's 600 s timeout, and the eval took
  14.9 of its 30 minutes. The agent loop sends no `max_tokens`; RL caps a turn at 2,048 with `rollout_max_tokens`.
- White Circle refused about half the RL checks at `max_concurrency: 1`: `whitecircle/leakage_guard/scored` ran
  0.375 to 0.75 per step, as [whitecircle-policy.md](../configs/whitecircle-policy.md#recommended-use) details.
- This Nebius key does not serve `TEACHER_MODEL=openai/gpt-oss-120b`. It serves GLM-5.3, GLM-5.3-Flash, GLM-5.4,
  Kimi-K3.1-Pro, MiniMax-M3.1-Flash, DeepSeek-V4.1-Flash, Nemotron-3.5-Super-VL, muse-spark-open and beam. The smoke
  data used `zai-org/GLM-5.3-Flash` as teacher and query model.
- The corpus audit fails a whole split on one page longer than its batch budget ("A full document exceeds
  max_batch_chars"), and on a query model that returns no text, which GLM-5.3-Flash did at random on the test split.

The smoke data in `smoke-data-v3` is for these runs only. Its 24 train questions are Kalshi markets that resolved
November 1 to 15, 12 YES and 12 NO, relabelled `train` because the WS1 build was not done. The 10 test questions
resolved November 20 to December 1, and the 2 val questions in late September. Firecrawl gave the corpus, 33 train
docs and 2 test docs at a cap of 150 credits a split, and the teacher's 72 episodes gave the 20 SFT rows.

## Budget

HF credits are **$150**, a hard stop unless the owner raises it. Before submitting, the launcher sums the account's
spend so far, every started job's running time at its flavor's price from `hf jobs hardware`, and refuses a launch
whose jobs, run to their full `--timeout`, could carry the total past `--budget` (default 150).

| Job | Flavor | Hours | $ | Purpose |
|---|---|---|---|---|
| `6b129dd8dccc34da944d0b3f` | h200 | 0.03 | 0.15 | container-code proof: `import forecaster, halo` |
| `6b129f945f905d9800550f04` | cpu-xl | 0.02 | 0.02 | `halo run create-whitecircle-policies` and a first White Circle probe |
| `6b12a463dccc34da944d2a83` | cpu-basic | 0.00 | 0.00 | the vLLM image's entrypoint and `PYTHONPATH` under HF Jobs |
| 8 jobs, `6b129f1f…` to `6b12b0ae…` | cpu-upgrade | 0.8 | 0.03 | smoke data: questions, corpus, teacher, SFT rows (five failed attempts included) |
| `6b12ae6f5f905d98005550e9` | h200 | 0.05 | 0.25 | SFT smoke |
| `6b12b0555f905d98005557a7`, `6b12b055dccc34da944d5dd0` | h200 ×2 jobs | 0.44 | 2.18 | RL smoke: trainer and vLLM server |
| `6b12b20edccc34da944d64e1` | h200 | 0.25 | 1.24 | eval smoke |
| **Total so far** | | | **3.87** | |
| Planned: SFT, full data | h200 | 4 | 20 | `num_train_epochs: 2` on about 3,000 rows (timeout 4 h) |
| Planned: RL, 100 steps | h200 ×2 jobs | 16 | 80 | the 8 h timeout on both jobs; the smoke's steps of 8 episodes took 4 to 38 s, so 100 steps of 32 should take nearer 2 h |
| Planned: eval | h200 | 4 | 20 | base, SFT and RL models on the 500 test questions, the RL checkpoints on val, about 1 h each |
| **Planned total** | | | **124** | leaves $26 for a rerun |
