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
between Oct 1 and Dec 1 2026. An unparsed answer scores as p=0.5. Both models ran under the RL
settings: thinking off, 2,048 tokens and two tool calls a turn, no final-answer prompt.

- Base model: 0.2363. It gave no parsed answer in 14.8% of runs.
- Trained model: 0.2306. It answered in every run.
- The paired difference is -0.006 ± 0.011, so the two are equal within noise.
- Without search the base model scores 0.2606 and the trained model 0.2589.
- On the 96 test questions with no document that mentions a later date, the base model scores
  0.2448 and the trained model 0.2513. On the other 41 they score 0.2165 and 0.1822.
- Market price alone: 0.2226. Trained model, three seeds averaged: 0.2223.
- Blended 15/85 with the market price, the base model scores 0.2153 and the trained model 0.2147,
  so the blend's gain does not come from training.
- On the 66 validation questions the base model scores 0.2590 and the trained model 0.2783.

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
the blend from that run's output directory. Training ran on HuggingFace Jobs, one H200 for SFT and two for RL,
with the manifest's finetune.command. The final run.command and a clean-checkout rerun are pending.

## What it builds on

The RL config is adapted from Halo's Gemma 4 environmental GRPO example. Teacher trajectories came
from zai-org/GLM-5.4 on Nebius Token Factory. Every question is from Polymarket. The RL and eval
corpora hold 1,925 documents found through Tavily and 510 through Firecrawl; the teacher corpus also
used GDELT. The owner's reused-work disclosure in builds_on is pending.

## Limits

The trained model does not beat the base model on Brier score: it is 0.006 better on test and worse
on validation, both within noise. The date filter reads publication dates, not text: about 15% of
test documents and 10% of training documents mention a date on or after the forecast date. The
trained model's edge on test comes from the 41 questions that have such a document: there it is
0.034 better than the base model (95% interval 0.002 to 0.065), and on the other 96 it is 0.006
worse (-0.021 to +0.037). It still answers every run on those 96, where the base model gave no
parsed answer in 16.3% of runs.

The White Circle reward term returned a verdict for 54% of the RL run's episodes, between 31% and
91% a step. The API's rate limit refused the rest, and those episodes got the term's neutral
score. A check of the 761 parsed test answers at one request a second had no refusals. It flagged
5 of the trained model's 411 answers and 1 of the base model's 350, and most of the six cite
events dated before the forecast date. None of the trained model's five is on a question with a
later-dated document, so this check does not see what those documents add.

The blend weight was fitted on 66 validation questions, and every question is from Polymarket. The
checkpoint, datasets, writeup and post are not public yet.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rajatwasan, 2026-12-02
