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
from it, and so is a document whose title or text names a full date after the forecast date. The
prompt contains no outcome or market price.

Training ran on Halo 1.3.0 in three stages. SFT used 433 teacher episodes from `zai-org/GLM-5.4` on
256 questions. An episode was kept when its answer parsed, it was shown no later-dated document and
its answer was within 0.25 of the market price; its Brier score played no part. Environmental GRPO
then ran 100 steps of 32 episodes on 405 questions, with one minus the Brier score as the reward.

RL taught the model to finish with an answer and left it overconfident. Each step trains on four
questions, so 100 steps visit a training question once, and the Brier score of its episodes did not
move during the run. The third stage fixes that with the model's own play. The model after RL
answered every train question four times, 1,620 episodes that score 0.2612, worse than a constant
0.5. One map from answer to resolution rate, `sigmoid(0.02 + 0.31 * logit(p))`, was fitted on all of
them. The base model was then fine-tuned on 1,555 of the episodes with each final probability
passed through the map. The map has two parameters, so an episode's target follows what the episode
said and how such answers resolved on average, not its own outcome. The submitted model is this
last adapter, one rank-64 LoRA on the base model. A White Circle policy that flags use of
information from after the forecast date checks its saved answers.

Resolved Polymarket questions are split by resolution date: train before September 2026, validation
in September, and test from October 1 through December 1. Duplicate events stay in one split.

The final forecast averages three seeds of the trained model and mixes that with the market price at
the forecast date, 35% model and 65% market. The weight was fitted on the validation split.

## Results

Strict Brier score on 137 test questions, mean of three seeds. Strict means a run with no parsed
answer scores as p=0.5. Lower is better. Both models ran under the settings RL trained with:
thinking off, 2,048 tokens a turn, two tool calls a turn and no final-answer prompt.

| Forecast | Strict Brier | Three seeds averaged | Runs with no parsed answer |
| --- | --- | --- | --- |
| Base model | 0.2394 | 0.2289 | 11.9% |
| After RL, before calibration | 0.2348 | 0.2278 | 0.0% |
| Trained model | 0.2227 | 0.2203 | 0.2% |
| Market price alone | | 0.2226 | |

The trained model scores 0.017 better than the base model, with a standard error of 0.014 and a 95%
bootstrap interval from -0.044 to 0.009. On validation it is 0.032 better (-0.070 to 0.003). Neither
interval clears zero alone; over the 203 questions of both splits the difference is 0.022, from
-0.044 to -0.001. The trained model answered 410 of 411 runs; the base model was still searching
when its turns ran out in 43 and gave an unparsable answer in 6.

Calibration is where the gain comes from. Before the third stage the model's answers below 10% came
true 21% of the time on test. After it most answers lie between 0.3 and 0.5, and the mean answer is
0.42 where 39% of test questions resolved yes. The model did not get better at telling questions
apart: the map's slope of 0.31 says its confidence carried about a third of the information it
claimed. A no-search run of the trained model was not made. The Results, Reliability and
Trajectories tabs show these test runs.

Three other training targets were tried after this one was scored and dropped on their validation
scores: teacher episodes passed through a map of their own with no RL after (0.2371 on validation
with 22% of runs unanswered, 0.2427 on test), and the model's answers mixed with the market price at
the forecast date at half weight (0.2649 on validation) and at full weight (0.2792 on validation,
0.2316 on test). Training toward the market price made the model confident again without the
market's knowledge.

### The earlier model and later-dated documents

A first version of the model was trained before the corpus dropped documents that name a later
date, on 280 SFT episodes picked for a Brier score of at most 0.2, with the White Circle policy as
a second reward term. On the unfiltered test corpus it scored 0.2306 against 0.2363 for the base
model. All of that edge came from the 41 test questions with a later-dated document, where it scored
0.1822 against 0.2165; on the other 96 it scored 0.2513 against 0.2448. With those documents
removed, the submitted model scores 0.2186 on the same 41 questions and the base model 0.2136, and
on the other 96 they score 0.2245 and 0.2504. Every other number on this page is the submitted
model's own.

### Validation under the RL settings

Both models were then scored on the 66 validation questions with thinking off, 2,048 tokens a turn,
two tool calls a turn and no final-answer prompt, three seeds each.

| Forecast | Strict Brier | Three seeds averaged | Runs with no parsed answer |
| --- | --- | --- | --- |
| Base model | 0.2705 | 0.2732 | 25.3% |
| After RL, before calibration | 0.2648 | 0.2586 | 0.0% |
| Trained model | 0.2386 | 0.2361 | 0.0% |
| Market price alone | | 0.2189 | |
| Always 0.5 | | 0.2500 | |

The trained model answered all 198 runs. The base model was still searching when its turns ran out
in 45 of 198 and gave an unparsable answer in 5 more. The trained model's mean forecast is 0.42
where 47% of the questions resolved yes.

The blend scores 0.2091 on the test split against 0.2226 for the market, 0.013 better with a 95%
bootstrap interval of -0.027 to -0.001. On the 66 validation questions, where its weight was
fitted, it scores 0.2128 against 0.2189.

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
eval. The tables used
`--no-final-nudge --no-thinking --max-tool-calls-per-turn 2 --max-tokens 2048` for both models. Then score the blend and export a run into this Space:

```bash
python3 -m forecaster.eval.blend --run-dir "$RUN" --questions "$QUESTIONS" --fit-run-dir "$VAL_RUN" --fit-questions "$VAL_QUESTIONS"
python3 -m forecaster.space.public_results --run-dir "$RUN" --name forecaster-calibrated --role SFT
```

Training and evaluation ran on HuggingFace Jobs with H200 GPUs: one for each SFT stage and each eval, two for RL.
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
Polymarket. The RL and eval corpora hold 1,736 documents found through Tavily and 426 through
Firecrawl; the teacher corpus also used GDELT. Trajectories here quote search snippets and short
article excerpts with their source urls. Dataset revisions, source licenses, the checkpoint revision
and the owner's reused-work disclosure remain to be supplied.

## Platforms used

| Platform | What ran there | How much |
| --- | --- | --- |
| Hugging Face | Jobs for SFT, RL and every eval on H200 GPUs; private datasets, checkpoints and this Space | The submitted model's stages took 28 minutes (first SFT), 3.8 hours on two H200s (RL), 35 minutes (the model's own episodes) and 59 minutes (last SFT); earlier training runs, three variants that were dropped and the evals also ran there; dollar total pending |
| Firecrawl | Search for dated news documents, and the corpus of each live forecast | 426 of the 2,162 documents in the RL and eval corpora; credit total pending |
| Nebius Token Factory | Teacher episodes with `zai-org/GLM-5.4` and search-query generation | 842 teacher episodes; spend total pending |
| OpenRouter | Evidence audits of teacher episodes | Usage total pending |
| White Circle | Halo for all training, and a leakage policy checked on the saved test answers | 772 answers checked at one request a second: 4 of the trained model's 410 flagged and 3 of the base model's 362. As a reward term in the earlier RL run the policy got a verdict for 54% of episodes, so the submitted run does not use it |

Tavily, which is not a partner platform, supplied the other 1,736 corpus documents.

## Limits

The text filter drops a document that names a full date after the forecast date: 51 of 347 test
documents, 21 of 149 validation documents and 201 of 1,939 training documents. It does not catch a
later event described without a date; before the filter, a manual check of the test corpus found
text about later events in roughly 5 to 8% of documents, mostly sidebars and related-story links.
The filter leaves 4 test, 5 validation and 2 train questions with no documents. Of the test
questions, 25 of 137 have a forecast date before the last train question resolved, and 36 of 66 on
validation.

The trained model's edge over the base model is within noise on each split alone and clears zero
only over both. The chosen model was picked among four on validation after all had been scored on
test, so the test number is not a single blind run. The gain is in calibration: the model is no
better than the base model at telling questions apart, and on the 41 test questions that once had a
later-dated document it scores slightly worse. The calibration map and the blend weight were fitted
on 405 train and 66 validation questions. Every question is from Polymarket, over two months. This
site shows saved artifacts and runs no inference or live search. General capability regressions
were not measured.
Public release, final review, public artifact links and the X post are owner actions.
