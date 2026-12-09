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
The Results, Reliability and Trajectories tabs show measured evaluation runs of the base and trained
models. The Fresh markets tab holds forecasts made on Dec 8 for nine open Polymarket markets that
close by Dec 13. None has resolved yet, so the tab shows no score.

## What and why

The project trains `google/gemma-4-26B-A4B-it` to forecast yes/no prediction-market questions.
A forecast includes its evidence, tool calls and probability so you can inspect how it was reached.
The comparison is Brier score against the base model; market prices provide a reference.

## Method

The agent searches a cached news corpus for each question, with at most six turns. Search returns
up to eight documents and read returns at most 12,000 characters. Documents with missing dates or
publication dates on or after the forecast date are excluded when building the corpus and retrieving
from it. The prompt contains no outcome or market price.

Training ran on Halo 1.3.0 in two stages. SFT used 280 teacher episodes from `zai-org/GLM-5.4`,
kept when the answer parsed and scored a Brier of at most 0.2. Environmental GRPO then ran 100 steps
of 32 episodes on 405 questions, with one minus the Brier score as the main reward and a White
Circle policy that flags use of information from after the forecast date as a reward term.

Resolved Polymarket questions are split by resolution date: train before September 2026, validation
in September, and test from October 1 through December 1. Duplicate events stay in one split.

The final forecast averages three seeds of the trained model and mixes that with the market price at
the forecast date, 15% model and 85% market. The weight was fitted on the validation split.

## Results

Strict Brier score on 137 test questions, mean of three seeds. Strict means a run with no parsed
answer scores as p=0.5. Lower is better.

| Forecast | Strict Brier | Runs with no parsed answer |
| --- | --- | --- |
| Base model, with a final-answer prompt | 0.2351 | 8.5% |
| Trained model, without that prompt | 0.2414 | 1.7% |
| Market price alone | 0.2226 | |
| Trained model, three seeds averaged, blended with the market | 0.2164 | |

The trained model does not beat the base model: the paired difference is 0.006 ± 0.012. What
training changed is reliability. During RL the share of episodes cut off before an answer fell from
22% to 0%, and the trained model answers without the extra prompt the base model needs.

The blend scores 0.006 ± 0.003 better than the market on the test split. On the 66 validation
questions the gain was 0.0015, and the trained model alone scored 0.264 there against 0.219 for the
market. The blend result is therefore suggestive, not established.

The test split was corrected on December 7. A market that resolves early usually resolves YES, and
the first split kept such markets even when their scheduled end lay after December 1, while markets
still open were left out. That inflated the YES rate. Those questions were dropped, which took the
split from 180 to 137, and the prompt now shows the scheduled close date. Every number here is on
the corrected split.

The Results tab shows valid-only Brier, strict Brier, format failures, log loss, ECE and empty-corpus
counts. Scores clamp probabilities to [0.01, 0.99]. Market rows marked "Matched" cover only the
questions that run answered, so they differ between runs. Reliability plots show one seed at a time.
In the Trajectories tab each `read` result is cut to 400 characters, so no full article is republished.

## Reproduce

For the local dashboard, from the private checkout:

```bash
python3 -m pip install -r forecaster/space/requirements.txt
python3 -m forecaster.space.app
```

Defaults load the exported runs under `results/`, or the synthetic fixtures when there are none. To
display other artifacts, set both `FORECASTER_RESULTS_DIR` and `FORECASTER_FRESH_DIR` before
starting the app. Selecting an empty results directory shows an empty dashboard. Artifacts are loaded
at startup; restart after replacing them. Keep credentials out of artifacts.

WS4's evaluation command, with an existing OpenAI-compatible model server, is:

```bash
python3 -m forecaster.eval.run_eval --model "$SERVED_NAME" --base-url http://localhost:8000/v1 --questions "$QUESTIONS" --corpus "$CORPUS" --seeds 0 1 2 --out /tmp/forecaster-results
```

The server is launched separately with `bash forecaster/eval/serve.sh` in the documented vLLM image.
Run it for base and trained models on identical questions, corpora and seeds, with `--no-final-nudge`
for the trained model. Then score the blend and export a run into this Space:

```bash
python3 -m forecaster.eval.blend --run-dir "$RUN" --questions "$QUESTIONS" --fit-run-dir "$VAL_RUN" --fit-questions "$VAL_QUESTIONS"
python3 -m forecaster.space.public_results --run-dir "$RUN" --name rl-checkpoint-100 --role RL
```

Training and evaluation ran on HuggingFace Jobs with H200 GPUs: one for SFT and each eval, two for RL.
Public checkpoint IDs, dataset revisions and a clean-checkout rerun remain pending.
The evaluation package uses the standard library and installs no dashboard dependencies.

### Artifact layout

```text
results/<model_slug>/summary.json
results/<model_slug>/trajectories_seed0.jsonl
results/<model_slug>/trajectories_seed1.jsonl
results/<model_slug>/trajectories_seed2.jsonl
results/<model_slug>/blend.json
fresh/forecasts.jsonl
fresh/*.json
```

Fresh JSON files contain a forecast record or list of records with `question_id`, `model`,
`probability` and optional binary `outcome`. WS4's ledger is also accepted; its original rows have no
outcome. Keep a forecast in one input file to avoid counting it twice. Nested raw `market.json`
snapshots are not interpreted as forecast records. Traces retain messages, reasoning and tool calls.
An exported run carries its role in `config.role`. Without one, roles use the base Hub ID and the
`forecaster-sft` / `forecaster-rl` suffixes; other names show as Other with their full model identity.

### Private Space deployment

Stage `app.py`, `requirements.txt`, `README.md`, `fixtures/` and `results/` from this directory at the Space root.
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

The base model is Google's `google/gemma-4-26B-A4B-it`. Halo 1.3.0 supplies training and Gradio 5.49.1
this dashboard. Teacher episodes came from `zai-org/GLM-5.4`. Every question and market price is from
Polymarket. The RL and eval corpora hold 1,925 documents found through Tavily and 510 through
Firecrawl; the teacher corpus also used GDELT. Trajectories here quote search snippets and short
article excerpts with their source urls. Dataset revisions, source licenses, the checkpoint revision
and the owner's reused-work disclosure remain to be supplied.

## Platforms used

| Platform | What ran there | How much |
| --- | --- | --- |
| Hugging Face | Jobs for SFT, RL and every eval on H200 GPUs; private datasets, checkpoints and this Space | Two RL runs of about 3.5 hours on two H200s each, two SFT runs and about ten evals; dollar total pending |
| Firecrawl | Search for dated news documents, and the corpus of each live forecast | 510 of the 2,435 documents in the RL and eval corpora; credit total pending |
| Nebius Token Factory | Teacher episodes with `zai-org/GLM-5.4` and search-query generation | 842 teacher episodes; spend total pending |
| OpenRouter | Evidence audits of teacher episodes | Usage total pending |
| White Circle | Halo for all training, and a leakage-guard policy scored during RL | The guard scored 56% of RL episodes and flagged 4% of those; the rest hit the API rate limit and were priced neutral |

Tavily, which is not a partner platform, supplied the other 1,925 corpus documents.

## Limits

The trained model does not beat the base model on Brier score, and the blend's gain over the market is
within about two standard errors. The blend weight was fitted on 66 validation questions. Every
question is from Polymarket, over two months. This dashboard reads saved artifacts and runs no
inference or live search. General capability regressions and a no-search ablation were not measured.
Public release, final review, public artifact links and the X post are owner actions.
