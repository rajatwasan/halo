# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: firecrawl, white-circle, nebius, openrouter
- Team lead: @rajatwasan
- Public submission branch: pending owner selection and release.

## What changed and why

The forecaster is a search-using agent for yes/no prediction-market questions. For each question it
searches and reads a cached news corpus, then answers with a probability. A document is in the
corpus only when it was published before the forecast date and its text names no later date.

Gemma 4 26B-A4B was trained on Halo 1.3.0 in three stages. SFT on teacher trajectories and
multi-turn environmental GRPO with a Brier reward gave a model that answers every run but is
overconfident: on the training questions its answers below 10% came true 31% of the time. So that
model answered every training question four times, one two-parameter map from answer to resolution
rate was fitted on all 1,620 episodes, and the base model was fine-tuned on 1,555 of those episodes
with each final probability passed through the map. The submitted model is that last adapter, one
rank-64 LoRA on the public base model. A White Circle leakage policy checks its saved answers.

The final forecast averages three seeds of the trained model and blends that with the market price
at the forecast date, with 35% weight on the model. The weight was fitted on the validation split.
The model's prompt does not contain the market price.

## Result

Strict Brier score, lower is better, mean of three seeds on 137 Polymarket test questions resolved
between Oct 1 and Dec 1 2026. An unparsed answer scores as p=0.5. Both models ran under the RL
settings: thinking off, 2,048 tokens and two tool calls a turn, no final-answer prompt.

- Base model: 0.2394. It gave no parsed answer in 11.9% of runs.
- Trained model: 0.2227. It gave no parsed answer in 1 of 411 runs.
- The paired difference is -0.017 ± 0.014 (95% interval -0.044 to +0.009).
- On the 66 validation questions the base model scores 0.2705, with no parsed answer in 25.3% of
  runs, and the trained model 0.2386. The paired difference is -0.032 (-0.070 to +0.003).
- Over all 203 validation and test questions the trained model is 0.022 better (-0.044 to -0.001).
- Market price alone: 0.2226. Three seeds averaged: base model 0.2289, trained model 0.2203.
- Blended with the market price, the base model scores 0.2183 at 10% weight and the trained model
  0.2091 at 35%. Each weight was fitted on that model's validation run.
- The model after RL, before the calibration stage, scores 0.2348 on test and 0.2648 on validation.

An earlier version of the model was trained before the corpus dropped documents that name a later
date, on SFT episodes picked by their Brier score. On the unfiltered test corpus it scored 0.2306
against 0.2363 for the base model, and all of that edge came from the 41 test questions with a
later-dated document. It was replaced.

The test split was corrected on Dec 7. Markets that resolved early while their scheduled end lay
past Dec 1 were dropped, which took the split from 180 to 137 questions, and the prompt now shows
the scheduled close date. All numbers above are on the corrected split.

## How to reproduce

The manifest's finetune.eval_command fetches the data, serves a model and scores it:

```bash
DATA_REPO="$DATA_REPO" bash forecaster/eval/reproduce.sh
```

Add `--no-final-nudge --no-thinking --max-tool-calls-per-turn 2 --max-tokens 2048` for the RL
settings, which the result above uses for both models. `python3 -m forecaster.eval.blend` scores
the blend from that run's output directory. Training ran on HuggingFace Jobs, one H200 for each SFT
stage and two for RL, with the manifest's finetune.command. The final run.command and a clean-checkout rerun are pending.

## What it builds on

The RL config is adapted from Halo's Gemma 4 environmental GRPO example. Teacher trajectories came
from zai-org/GLM-5.4 on Nebius Token Factory. Every question is from Polymarket. The RL and eval
corpora hold 1,736 documents found through Tavily and 426 through Firecrawl; the teacher corpus also
used GDELT. The owner's reused-work disclosure in builds_on is pending.

## Limits

The trained model's edge over the base model is within noise on each split alone; it clears zero
only when the 203 validation and test questions are pooled. Three other training targets were tried
after this one was scored (teacher episodes passed through a map of their own, and the model's
answers mixed with the market price at half and at full weight). All three scored worse on
validation and were dropped, so the test number is not a single blind run.

The gain is in calibration, not in telling questions apart. The fitted map has a slope of 0.31 on
the log-odds, so most of the trained model's answers lie between 0.3 and 0.5: on test its mean
answer is 0.42 where 39% of questions resolved yes. On the 41 test questions that once had a
later-dated document it scores 0.2186 against 0.2136 for the base model. A no-search run of the
trained model was not made.

The text filter drops a document that names a full date after the forecast date: 51 of 347 test
documents, 21 of 149 validation documents and 201 of 1,939 training documents. It does not catch a
later event described without a date. It leaves 4 test, 5 validation and 2 train questions with no
documents.

The White Circle policy was not part of the reward. An earlier RL run used it as a reward term and
the API's rate limit refused 46% of its checks. Checked afterwards at one request a second, with no
refusals, the policy flagged 4 of the trained model's 410 parsed test answers and 3 of the base
model's 362.

The blend weight was fitted on 66 validation questions, and every question is from Polymarket. The
checkpoint, datasets, writeup and post are not public yet.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rajatwasan, 2026-12-02
