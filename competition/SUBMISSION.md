# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: firecrawl, white-circle, nebius, openrouter
- Team lead: @rajatwasan
- Public submission branch: `work` of https://github.com/rajatwasan/halo
- Writeup: https://huggingface.co/spaces/rawace/agentic-forecaster
- Model: https://huggingface.co/rawace/gemma-4-26b-a4b-forecaster-lora
- Data: https://huggingface.co/datasets/rawace/forecaster-polymarket-news

## What changed and why

I built a forecaster for yes/no prediction-market questions. For each question it searches and
reads a cached news corpus, then answers with a probability. A document is in the corpus only when
it was published before the forecast date and its text names no later date.

I trained Gemma 4 26B-A4B on Halo 1.3.0 in three stages. SFT on teacher trajectories and
multi-turn environmental GRPO with a Brier reward gave a model that answers every run but is
overconfident: on the training questions its answers below 10% came true 31% of the time. So I had
that model answer every training question four times, fitted one two-parameter map from answer to
resolution rate on all 1,620 episodes, and fine-tuned the base model on 1,555 of those episodes
with each final probability passed through the map. The submitted model is that last adapter, one
rank-64 LoRA on the public base model. A White Circle leakage policy checks its saved answers.

The final forecast averages the seeds of the trained model and blends that with the market price
at the forecast date, with 35% weight on the model. The weight was fitted on the validation split.
The model's prompt does not contain the market price.

## Result

Strict Brier score, lower is better, on 137 Polymarket test questions resolved between Oct 1 and
Dec 1 2026. An unparsed answer scores as p=0.5. Both models ran under the RL settings: thinking
off, 2,048 tokens and two tool calls a turn, no final-answer prompt. Each number is the mean of
four runs of three seeds, because one run's mean moves by up to 0.009 between runs with the same
seeds.

- Base model: 0.2333 (runs: 0.2394, 0.2302, 0.2307, 0.2328). No parsed answer in 12.1% of runs.
- Trained model: 0.2245 (runs: 0.2227, 0.2244, 0.2279, 0.2228). No parsed answer in 3 of 1,644 runs.
- The paired difference is -0.009 ± 0.013 (95% interval -0.035 to +0.016), which is within noise.
- On the 66 validation questions, two runs each, the base model scores 0.2724 with no parsed answer
  in 26.0% of runs, and the trained model 0.2387. The paired difference is -0.034 (-0.071 to +0.001).
- Over all 203 validation and test questions the trained model is 0.017 better (-0.039 to +0.004).
- Market price alone: 0.2226. All seeds averaged: base model 0.2283, trained model 0.2218.
- Blended with the market price, the base model scores 0.2177 at 10% weight and the trained model
  0.2094 at 35%, which is 0.013 better than the price alone (-0.026 to -0.001). Each weight was
  fitted on that model's validation runs.
- The model after RL, before the calibration stage, scored 0.2348 on test and 0.2648 on validation
  in one run.

An earlier version of the model was trained before the corpus dropped documents that name a later
date, on SFT episodes picked by their Brier score. On the unfiltered test corpus it scored 0.2306
against 0.2363 for the base model, and all of that edge came from the 41 test questions with a
later-dated document. I replaced it.

The test split was corrected on Dec 7. Markets that resolved early while their scheduled end lay
past Dec 1 were dropped, which took the split from 180 to 137 questions, and the prompt now shows
the scheduled close date. All numbers above are on the corrected split.

## How to reproduce

The manifest's run.command downloads the public data, serves the trained adapter and scores three
seeds on the test split, in the `halo:vllm-0.32.0` image on one H200:

```bash
DATA_REPO=rawace/forecaster-polymarket-news LORA_PATH=rawace/gemma-4-26b-a4b-forecaster-lora SERVED_NAME=forecaster MAX_LORA_RANK=64 bash forecaster/eval/reproduce.sh --no-final-nudge --no-thinking --max-tool-calls-per-turn 2 --max-tokens 2048
```

Without `LORA_PATH`, `SERVED_NAME` and `MAX_LORA_RANK` it scores the base model; that is the
manifest's finetune.eval_command. `python3 -m forecaster.eval.blend` scores the blend from a run's
output directory. Training ran on HuggingFace Jobs, one H200 for each SFT stage and two for RL,
with the manifest's finetune.command.

## What it builds on

The RL config is adapted from Halo's Gemma 4 environmental GRPO example. Teacher trajectories came
from zai-org/GLM-5.4 on Nebius Token Factory. Every question is from Polymarket. The RL and eval
corpora hold 1,736 documents found through Tavily and 426 through Firecrawl; the teacher corpus also
used GDELT. I reused no other published work.

## Limits

The trained model's edge over the base model is within noise on test, on validation and on both
together. I tried three other training targets after this one was scored (teacher episodes passed
through a map of their own, and the model's answers mixed with the market price at half and at
full weight). All three scored worse on validation and were dropped, so the test number is not a
single blind run. What the trained model does reliably is answer.

The gain is in calibration, not in telling questions apart. The fitted map has a slope of 0.31 on
the log-odds, so 70% of the trained model's test answers lie between 0.3 and 0.5, and its mean
answer is 0.42 where 39% of questions resolved yes. A no-search run of the trained model was not
made.

The text filter drops a document that names a full date after the forecast date: 51 of 347 test
documents, 21 of 149 validation documents and 201 of 1,939 training documents. It does not catch a
later event described without a date. It leaves 4 test, 5 validation and 2 train questions with no
documents.

The White Circle policy was not part of the reward. An earlier RL run used it as a reward term and
the API's rate limit refused 46% of its checks. Checked afterwards at one request a second, with no
refusals, the policy flagged 4 of the trained model's 410 parsed answers in the first test run and
3 of the base model's 362.

The blend weight was fitted on 66 validation questions, and every question is from Polymarket.
Agent trajectories are not attached, and the post on X is not up yet at this commit.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rajatwasan, 2026-12-02
