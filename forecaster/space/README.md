---
title: Agentic forecaster
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
---

# Agentic forecaster

Team lead: @rajatwasan

A forecasting project for the White Circle Halo Competition, track `ft-gemma`.
This Space currently shows synthetic fixtures. Model evaluations, trained checkpoints and platform
usage totals are pending. Fixture scores are interface examples and support no claim of improvement.

## What and why

The project aims to improve binary prediction-market forecasts from `google/gemma-4-26B-A4B-it`.
A forecast includes its evidence, tool calls and probability so you can inspect how it was reached.
The target comparison is Brier score against the base model; market prices provide a reference.

## Method

The shared agent searches a cached corpus for each question, with at most six turns. Search returns
up to eight documents and read returns at most 12,000 characters. Documents with missing dates or
publication dates on or after the forecast date are excluded when building the corpus and retrieving
from it. The prompt contains no outcome or market price.

The planned training stages are teacher-trajectory SFT followed by environmental GRPO using Halo 1.3.0.
Resolved questions are split by resolution date: train before September 2026, validation in September,
and test from October 1 through December 1. Duplicate events stay in one split. Fresh forecasts freeze
new evidence before resolution. Checkpoints, training runs and leakage audits need final evidence.

## Results

Measured base, SFT and RL results are pending. The Results tab reads WS4 summaries without changing
them. It shows valid-only Brier, strict Brier with invalid answers scored at p=0.5, format failures,
log loss, ECE and empty-corpus counts. Scores clamp probabilities to [0.01, 0.99]. Summary values are
means across seeds, with population standard deviation reported for Brier.

Market Brier is matched to each run's valid answers with known prices. These subsets can differ
between models. WS4 summaries do not provide market calibration or market log loss, so those cells
stay blank. Reliability plots show one seed at a time and use the same bins as `forecaster.metrics.ece`.

The fresh leaderboard counts every saved forecast, including repeated questions, timestamps and seeds.
Only explicit binary outcomes are scored; unresolved forecasts remain pending. This view does not
establish an event-level benchmark or ensure that an externally supplied outcome was added correctly.

## Reproduce

For the local dashboard, from the private checkout:

```bash
python3 -m pip install -r forecaster/space/requirements.txt
python3 -m forecaster.space.app
```

Defaults load the bundled synthetic fixtures. To display evaluation artifacts, set both
`FORECASTER_RESULTS_DIR` and `FORECASTER_FRESH_DIR` to directories containing real outputs before
starting the app. Selecting an empty results directory shows an empty dashboard. Artifacts are loaded
at startup; restart after replacing them. Keep credentials out of artifacts.

WS4's evaluation command, with an existing OpenAI-compatible model server, is:

```bash
python3 -m forecaster.eval.run_eval --model "$SERVED_NAME" --base-url http://localhost:8000/v1 --questions "$QUESTIONS" --corpus "$CORPUS" --seeds 0 1 2 --out /tmp/forecaster-results
```

The server is launched separately with `bash forecaster/eval/serve.sh` in the documented vLLM image.
Run the same evaluation for base and trained models against identical questions, corpora and seeds.
Final checkpoint IDs, dataset revisions, serving hardware and clean-checkout results remain pending.
The evaluation package uses the standard library and installs no dashboard dependencies.

### Artifact layout

```text
results/<model_slug>/summary.json
results/<model_slug>/trajectories_seed0.jsonl
results/<model_slug>/trajectories_seed1.jsonl
results/<model_slug>/trajectories_seed2.jsonl
fresh/forecasts.jsonl
fresh/*.json
```

Fresh JSON files contain a forecast record or list of records with `question_id`, `model`,
`probability` and optional binary `outcome`. WS4's ledger is also accepted; its original rows have no
outcome. Keep a forecast in one input file to avoid counting it twice. Nested raw `market.json`
snapshots are not interpreted as forecast records. Traces retain messages, reasoning and tool calls.
Model roles use the base Hub ID and the `forecaster-sft` / `forecaster-rl` suffixes; other names show
as Other with their full model identity.

### Private Space deployment

Stage `app.py`, `requirements.txt`, `README.md` and `fixtures/` from this directory at the Space root.
Also include `forecaster/__init__.py`, `forecaster/schema.py` and `forecaster/metrics.py` under
`forecaster/` so the app imports the shared contract. The deployment helper stages exactly these
files and refuses an existing public Space:

```bash
python3 -m forecaster.space.deploy --repo-id "$HF_USER/agentic-forecaster"
```

It reads `HF_TOKEN` from the environment, uses free CPU hardware and creates a private Gradio Space.
It never changes repository visibility. The local command can stage a bundle without network access:

```bash
python3 -m forecaster.space.deploy --stage-only /tmp/forecaster-space
```

## Third-party materials

The planned base model is Google's `google/gemma-4-26B-A4B-it`; pin its revision and verify its model
card before final submission. Halo 1.3.0 supplies training. Gradio 5.49.1 supplies this dashboard.
Question adapters target Polymarket, Kalshi, Metaculus and Manifold; corpus providers target GDELT,
Firecrawl and optional CC-NEWS. The bundled question and corpus fixtures are hand-made synthetic data.
Final dataset revisions, source licenses, checkpoint revisions and the owner's reused-work disclosure
remain to be supplied. No third-party article corpus is bundled with this Space.

## Platforms used

| Platform | Intended role | Evidence status |
| --- | --- | --- |
| Hugging Face | Private datasets, checkpoints, Jobs and this Space | Deployment and compute evidence pending |
| Firecrawl | Date-bounded test, validation and fresh corpora | Usage totals pending WS2/WS4 |
| Nebius Token Factory | Query generation and teacher trajectories | Configured teacher `Qwen/Qwen3-30B-A3B-Instruct-2507`; generation evidence pending WS5 |
| OpenRouter | Leakage audits | Judge identity, runs and usage totals pending |
| White Circle | Halo training and a leakage guard | Quota, reward integration and usage evidence pending WS3/WS6 |

## Limits

This dashboard reads artifacts and performs no inference or live search. It cannot establish provenance
or absence of leakage from a summary alone. General capability regressions, sharpness, no-search
ablations and final three-seed gains require measured evaluation evidence. Public release, final review,
public artifact links and the X post are owner actions.
