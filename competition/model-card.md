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

One LoRA adapter of rank 64 over the attention projections of the language model. It loads on the
unmodified base model.

## Use

Serve it beside the base model with vLLM:

```bash
vllm serve google/gemma-4-26B-A4B-it --enable-lora --max-lora-rank 64 --lora-modules forecaster=rawace/gemma-4-26b-a4b-forecaster-lora --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4
```

The code that runs the agent and scores it is in the competition fork,
[rajatwasan/halo](https://github.com/rajatwasan/halo/tree/work/forecaster), under `forecaster/`. The data is in
[rawace/forecaster-polymarket-news](https://huggingface.co/datasets/rawace/forecaster-polymarket-news) and the writeup is at
[spaces/rawace/agentic-forecaster](https://huggingface.co/spaces/rawace/agentic-forecaster).

## Training

Halo 1.3.0 on H200 GPUs, in three stages. Every stage reads a corpus with no document that names a
date after the forecast date.

1. SFT on 433 teacher episodes, chosen without their scores: LoRA rank 64, alpha 128, three epochs.
2. Multi-turn environmental GRPO on that model: 100 steps of 32 episodes on 405 questions, reward
   one minus the Brier score, thinking off, 2,048 tokens and two tool calls a turn. The model then
   answered every run but was overconfident.
3. Calibration. The model of stage 2 answered each train question four times. One map,
   `sigmoid(0.02 + 0.31 * logit(p))`, was fitted on all 1,620 answers against their outcomes, and
   the base model was fine-tuned on 1,555 of the episodes with each final probability passed
   through it: LoRA rank 64, alpha 128, three epochs. This adapter is the result.

## Results

Strict Brier score, lower is better; a run with no parsed answer scores as p=0.5. Both models ran
under the RL settings, three seeds a run. Test is the mean of four runs of each model and
validation the mean of two.

| Split | Base | Trained | Runs with no parsed answer, base / trained |
| --- | --- | --- | --- |
| Test, 137 questions | 0.2333 | 0.2245 | 12.1% / 0.2% |
| Validation, 66 questions | 0.2724 | 0.2387 | 26.0% / 0.0% |

The paired difference is -0.009 on test (95% interval -0.035 to +0.016), -0.034 on validation
(-0.071 to +0.001) and -0.017 over both (-0.039 to +0.004). A run's mean moves from run to run: the
four test runs gave 0.2394, 0.2302, 0.2307 and 0.2328 for the base model and 0.2227, 0.2244, 0.2279
and 0.2228 for the trained one. The market price alone scores 0.2226 on test and 0.2189 on
validation. Averaged over its seeds and blended 35/65 with the market price, the trained model
scores 0.2094 on test.

## Limits

Every question is from Polymarket over a few months of 2026. The gain is in calibration: most
answers lie between 0.3 and 0.5, and the model is no better than the base model at telling
questions apart. Its edge is within noise on each split and on both together. The corpus filter catches a later
date written in a document's text, not a later event described without one; the dataset card gives
the numbers. A no-search run and general capability regressions were not measured.
