# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: firecrawl, white-circle, nebius, openrouter
- Team lead: @rajatwasan
- Public submission branch: pending owner selection and release.

## What changed and why

The forecaster is a search-using agent for yes/no prediction-market questions. For each question it
searches and reads a cached news corpus that holds nothing published on or after the forecast date,
then answers with a probability. Gemma 4 26B-A4B was trained in two stages on Halo 1.3.0: SFT on
teacher trajectories, then multi-turn environmental GRPO with a Brier reward and a White Circle
leakage guard as a reward term.

The final forecast averages three seeds of the trained model and blends that with the market price
at the forecast date, with 15% weight on the model. The weight was fitted on the validation split.
The model's prompt does not contain the market price.

## Result

Strict Brier score, lower is better, mean of three seeds on 137 Polymarket test questions resolved
between Oct 1 and Dec 1 2026. An unparsed answer scores as p=0.5.

- Base model, with a final-answer prompt: 0.2351. It gave no parsed answer in 8.5% of runs.
- Trained model, without that prompt: 0.2414. It gave no parsed answer in 1.7% of runs.
- The paired difference is 0.006 ± 0.012, so the two are equal within noise.
- Market price alone: 0.2226. Trained model blended with it: 0.2164.

Those two runs differ from each other and from RL in their settings. On the 66 validation questions,
with both models under the RL settings, the base model scores 0.2590 and gives no parsed answer in
25.3% of runs; the trained model scores 0.2783 and always answers.

The test split was corrected on Dec 7. Markets that resolved early while their scheduled end lay
past Dec 1 were dropped, which took the split from 180 to 137 questions, and the prompt now shows
the scheduled close date. All numbers above are on the corrected split.

## How to reproduce

The manifest's finetune.eval_command fetches the data, serves a model and scores it:

```bash
DATA_REPO="$DATA_REPO" bash forecaster/eval/reproduce.sh
```

Add `--no-final-nudge` for the trained model on test, and
`--no-final-nudge --no-thinking --max-tool-calls-per-turn 2 --max-tokens 2048` for the RL settings. `python3 -m forecaster.eval.blend` scores the blend
from that run's output directory. Training ran on HuggingFace Jobs, one H200 for SFT and two for RL,
with the manifest's finetune.command. The final run.command and a clean-checkout rerun are pending.

## What it builds on

The RL config is adapted from Halo's Gemma 4 environmental GRPO example. Teacher trajectories came
from zai-org/GLM-5.4 on Nebius Token Factory. Every question is from Polymarket. The RL and eval
corpora hold 1,925 documents found through Tavily and 510 through Firecrawl; the teacher corpus also
used GDELT. The owner's reused-work disclosure in builds_on is pending.

## Limits

The trained model does not beat the base model on Brier score, on test or on validation under the
RL settings. The date filter reads publication dates, so some documents carry later text. The blend's gain over the market is
0.006 ± 0.003 on the test split and 0.0015 on validation, so it is not established. The blend weight
was fitted on 66 validation questions, and every test question is from Polymarket. The checkpoint,
datasets, writeup and post are not public yet.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rajatwasan, 2026-12-02
