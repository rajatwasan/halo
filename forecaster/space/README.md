---
title: Agentic forecaster
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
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
answer scores as p=0.5. Lower is better. Both models ran under the settings RL trained with:
thinking off, 2,048 tokens a turn, two tool calls a turn and no final-answer prompt.

| Forecast | Strict Brier | Three seeds averaged | Runs with no parsed answer |
| --- | --- | --- | --- |
| Base model | 0.2363 | 0.2292 | 14.8% |
| Trained model | 0.2306 | 0.2223 | 0.0% |
| Base model, no search | 0.2606 | 0.2584 | 0.0% |
| Trained model, no search | 0.2589 | 0.2496 | 0.0% |
| Market price alone | | 0.2226 | |

The trained model scores 0.006 better than the base model, which is within noise: the paired
difference has a standard error of 0.011, and on the seed average the 95% bootstrap interval runs
from -0.028 to 0.015. On validation the sign is the other way. What training changed is
reliability. The trained model answered all 411 runs; the base model was still searching when its
turns ran out in 49 and gave an unparsable answer in 12. During RL the share of episodes cut off
before an answer fell from 22% to 0%.

Search helps both models by about 0.03. Averaged over three seeds, the trained model matches the
market price without seeing it.

### First test runs, under other settings

The first test runs left thinking on and allowed 4,096 tokens a turn and any number of tool calls,
and the base model got a final-answer prompt that the trained model did not. There the base model
scored 0.2351 with 8.5% of runs unanswered, and the trained model 0.2414 with 1.7%. The Results,
Reliability and Trajectories tabs and the blend below come from these runs.

### Validation under the RL settings

Both models were then scored on the 66 validation questions with thinking off, 2,048 tokens a turn,
two tool calls a turn and no final-answer prompt, three seeds each.

| Forecast | Strict Brier | Three seeds averaged | Runs with no parsed answer |
| --- | --- | --- | --- |
| Base model | 0.2590 | 0.2610 | 25.3% |
| Trained model | 0.2783 | 0.2697 | 0.0% |
| Market price alone | | 0.2189 | |
| Always 0.5 | | 0.2500 | |

The trained model answered all 198 runs. The base model was still searching when its turns ran out
in 47 of 198 and gave an unparsable answer in 3 more. Accuracy did not improve: trained minus base on
the seed average is 0.009, with a 95% bootstrap interval of -0.030 to 0.050. Both models score worse
than a constant 0.5 on this split, and the trained model's mean forecast is 0.30 where 47% of the
questions resolved yes.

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

To build this site locally, from the private checkout:

```bash
python3 -m pip install markdown-it-py
python3 -m forecaster.space.site --out /tmp/forecaster-site
python3 -m http.server --directory /tmp/forecaster-site
```

It reads the exported runs under `results/` and the ledger under `fresh/`; `--results` and `--fresh`
point it at other artifacts. The page fetches trajectory files, so open it through a web server and
not as a file. Keep credentials out of artifacts.

One command scores a model in the `halo:vllm-0.32.0` image. It fetches the questions and corpus,
serves the model, runs three seeds and stops the server:

```bash
DATA_REPO="$DATA_REPO" bash forecaster/eval/reproduce.sh
```

`MODEL`, `LORA_PATH` and `SERVED_NAME` choose the model and `SPLIT` the split; arguments go to the
eval. The first test runs used no arguments for the base model and `--no-final-nudge` for the trained one.
The tables under the RL settings used
`--no-final-nudge --no-thinking --max-tool-calls-per-turn 2 --max-tokens 2048` for both models, with
`--no-search` for the no-search rows. Then score the blend and export a run into this Space:

```bash
python3 -m forecaster.eval.blend --run-dir "$RUN" --questions "$QUESTIONS" --fit-run-dir "$VAL_RUN" --fit-questions "$VAL_QUESTIONS"
python3 -m forecaster.space.public_results --run-dir "$RUN" --name rl-checkpoint-100 --role RL
```

Training and evaluation ran on HuggingFace Jobs with H200 GPUs: one for SFT and each eval, two for RL.
Public checkpoint IDs, dataset revisions and a clean-checkout rerun remain pending.
The evaluation package uses the standard library alone.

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
`probability` and optional binary `outcome`. The live forecaster's ledger is also accepted; its original rows have no
outcome. Keep a forecast in one input file to avoid counting it twice. Nested raw `market.json`
snapshots are not interpreted as forecast records. Traces retain messages, reasoning and tool calls.
An exported run carries its role in `config.role`. Without one, roles use the base Hub ID and the
`forecaster-sft` / `forecaster-rl` suffixes; other names show as Other with their full model identity.

### Private Space deployment

The deployment helper builds the site, stages it with this file and refuses an existing public
Space:

```bash
python3 -m forecaster.space.deploy --repo-id "$HF_USER/agentic-forecaster"
```

It reads `HF_TOKEN` from the environment and creates a private static Space, which runs on no hardware.
It never changes repository visibility. The local command can stage a bundle without network access:

```bash
python3 -m forecaster.space.deploy --stage-only /tmp/forecaster-space
```

## Third-party materials

The base model is Google's `google/gemma-4-26B-A4B-it`. Halo 1.3.0 supplies training and
markdown-it-py renders this page. Teacher episodes came from `zai-org/GLM-5.4`. Every question and market price is from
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

The date filter works on a document's publication date, not on its text. A search for dates finds
one on or after the forecast date in about 15% of test documents and 10% of training documents;
some are scheduled events and some are text added to the page later. A manual check of the test
corpus found text about later events in roughly 5 to 8% of documents, mostly sidebars and
related-story links, and the same in two train documents that three SFT
episodes read. Most train documents were not checked by hand. Both models search the same corpus, so
this affects the absolute scores more than the comparison. Of the test questions, 25 of 137 have a
forecast date before the last train question resolved, and 36 of 66 on validation.

The trained model's edge over the base model on test is within noise and reverses on validation, and the blend's gain over the market is
within about two standard errors. The blend weight was fitted on 66 validation questions. Every
question is from Polymarket, over two months. This site shows saved artifacts and runs no
inference or live search. General capability regressions were not measured.
Public release, final review, public artifact links and the X post are owner actions.
