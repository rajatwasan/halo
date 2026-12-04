# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: firecrawl, white-circle, nebius, openrouter
- Team lead: @rajatwasan
- Public submission branch: pending owner selection and release.

## What changed and why

The shared forecaster package runs a search-using agent over date-bounded cached corpora.
The Space displays evaluation summaries, calibration, trajectories and frozen fresh forecasts.
It currently contains synthetic fixtures. SFT and RL training evidence is pending.

## Result

Measured base and trained Brier scores are pending. The manifest contains no fixture scores.

## How to reproduce

The manifest's finetune.eval_command scores an already served model:

```bash
python3 -m forecaster.eval.run_eval --model "$SERVED_NAME" --base-url http://localhost:8000/v1 --questions "$QUESTIONS" --corpus "$CORPUS" --seeds 0 1 2 --out /tmp/forecaster-results
```

Set the model name and question/corpus paths, and start its server as the Space writeup describes.
The final run.command, artifact revisions, hardware and clean-checkout evidence remain pending.

## What it builds on

The owner's reused-work disclosure remains pending. The Space writeup lists planned third-party
materials; generated_with stays empty until the teacher run produces the training data.

## Limits

No measured improvement, trained checkpoint or final dataset is claimed. Partner usage totals,
public artifact links and the final evaluation need upstream evidence. The owner handles public
release and final review.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rajatwasan, 2026-12-02
