---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
license: gemma
tags:
- forecasting
- tool-use
- lora
- halo
- halo-competition
---

# Gemma 4 26B-A4B forecaster (LoRA)

A LoRA adapter that turns `google/gemma-4-26B-A4B-it` into a search-using forecaster for yes/no
prediction-market questions, made for the White Circle Halo Competition (track `ft-gemma`). The
agent searches and reads a date-bounded news corpus for at most six turns, then answers with
`<probability>0.xx</probability>`.

## What is in this repository

One adapter of rank 128 over the attention projections of the language model. Training produced two
rank-64 adapters: SFT on 433 teacher episodes, then environmental GRPO on top of the model with the
SFT adapter merged in. This adapter stacks the factors of both, so it applies the same update as the
two together and loads on the unmodified base model.

## Use

Serve it beside the base model with vLLM, with a LoRA rank limit of at least 128:

```bash
vllm serve google/gemma-4-26B-A4B-it --enable-lora --max-lora-rank 128 --lora-modules forecaster=<this repository> --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4
```

The code that runs the agent and scores it is in the competition fork under `forecaster/`.

## Training

Halo 1.3.0 on H200 GPUs. SFT: LoRA rank 64, alpha 128, three epochs. RL: multi-turn environmental
GRPO, 100 steps of 32 episodes on 405 questions, reward one minus the Brier score, thinking off,
2,048 tokens and two tool calls a turn. The SFT episodes were chosen without their scores, and both
stages read a corpus with no document that names a date after the forecast date.

## Results

Strict Brier score, lower is better; a run with no parsed answer scores as p=0.5. Three seeds, both
models under the RL settings.

| Split and settings | Base | Trained | Runs with no parsed answer, base / trained |
| --- | --- | --- | --- |
| Test, 137 questions | 0.2394 | 0.2348 | 11.9% / 0.0% |
| Validation, 66 questions | 0.2705 | 0.2648 | 25.3% / 0.0% |

The difference in accuracy is within noise on both splits. Training taught the model to finish with
a parsed answer inside its turn budget without being prompted for one. The market price alone scores
0.2226 on test and 0.2189 on validation; the trained model's three-seed average scores 0.2278 and
0.2586.

## Limits

Every question is from Polymarket over a few months of 2026. Both models score worse than a constant
0.5 on validation, and on test the trained model's answers below 10% come true 21% of the time. The
corpus filter catches a later date written in a document's text, not a later event described without
one; the dataset card gives the numbers. A no-search run and general capability regressions were not
measured.
