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

I built this for the White Circle Halo Competition, track `ft-gemma`. The short version: I trained
Gemma 4 26B to forecast yes/no Polymarket questions by searching old news, and the main thing I
learnt is that the model's problem was never finding the news. It was being way too sure of itself.

- Model: [rawace/gemma-4-26b-a4b-forecaster-lora](https://huggingface.co/rawace/gemma-4-26b-a4b-forecaster-lora)
- Data: [rawace/forecaster-polymarket-news](https://huggingface.co/datasets/rawace/forecaster-polymarket-news)
- Code: [rajatwasan/halo, branch work](https://github.com/rajatwasan/halo/tree/work/forecaster)

The Results, Reliability and Trajectories tabs show one real test run of the base model and one of
the trained model (the first of the four I ended up doing). The Fresh markets tab has forecasts I
made on Dec 8 for nine open Polymarket markets that close by Dec 13. I have not scored those yet, so
that tab shows no score.

## What and why

I like prediction markets and I wanted to see if a small open model can do the job of a forecaster:
read what was known on a given day and put a number on a yes/no question. So the project trains
`google/gemma-4-26B-A4B-it` to do that with two tools, search and read. Every forecast keeps its
tool calls, the stuff it read and the final probability, so you can open one and see how it got
there. I score it with the Brier score against the base model, and I keep the market price next to
it as the bar that is really hard to beat.

## Method

For each question the agent gets at most six turns over a cached news corpus. Search returns up to
eight documents and read returns at most 12,000 characters. A document is only in the corpus if it
was published before the forecast date, and I also drop any document whose title or text names a
full date after it. The prompt has no outcome and no market price in it.

Questions are resolved Polymarket markets, split by when they resolved: train is before September
2026, validation is September, test is October 1 through December 1. Markets about the same event
stay in one split.

Training ran on Halo 1.3.0 and took three stages. The third one was not in the plan.

1. SFT on teacher episodes. I had `zai-org/GLM-5.4` play the agent on train questions and kept 433
   episodes over 256 questions. An episode stays if its answer parsed, it saw no later dated
   document and its answer is within 0.25 of the market price. I did not look at its Brier score to
   pick it.
2. Environmental GRPO, 100 steps of 32 episodes on 405 questions, reward is one minus the Brier
   score.
3. Calibration on the model's own episodes. More on this below, its the part that actually moved
   the score.

What RL did was teach the model to finish. The base model runs out of turns still searching in
about 12% of test runs, and after RL that went to basically zero. What RL did not do is make the
forecasts better. Each step trains on four questions, so 100 steps see every train question once,
and the Brier score of the episodes just did not move during the run. And the model came out
overconfident: when it said under 10%, the thing happened 21% of the time on test.

So I let that model answer every train question four times. That gave 1,620 episodes with a Brier
of 0.2612, which is worse than saying 0.5 every time, kinda embarrassing. I fitted one small map
from the answer to how often such answers came true, `sigmoid(0.02 + 0.31 * logit(p))`, on all of
them. Then I fine tuned the base model again on 1,555 of those episodes, same searches and same
reasoning, but with each final probability passed through the map. The map only has two
parameters, so an episode's target depends on what the episode said and on how answers like it
resolved on average. It does not depend on that question's own outcome. The model I'm submitting is
this last adapter, one rank 64 LoRA on the base model.

After training I ran a White Circle policy over the saved answers. It flags an answer that uses
information from after the forecast date.

The final forecast averages the seeds of the trained model and mixes that with the market price at
the forecast date, 35% model and 65% market. I fitted that weight on validation only.

## Results

Strict Brier score on the 137 test questions, lower is better. Strict means a run with no parsed
answer counts as 0.5. Both models ran with the settings RL trained with: thinking off, 2,048 tokens
a turn, two tool calls a turn, no final answer prompt.

| Forecast | Strict Brier | All seeds averaged | Runs with no parsed answer |
| --- | --- | --- | --- |
| Base model, 4 runs | 0.2333 | 0.2283 | 12.1% |
| After RL, before calibration, 1 run | 0.2348 | 0.2278 | 0.0% |
| Trained model, 4 runs | 0.2245 | 0.2218 | 0.2% |
| Market price alone | | 0.2226 | |

A run is three seeds. Here is why there are four of them. My first pair of runs said 0.2394 for the
base model and 0.2227 for mine, a gap of 0.017, and I was pretty happy with that. Then I reran the
exact same thing for the reproducibility check and the base model came back at 0.2302. Same seeds,
same data. The server batches requests differently every time, so a seed does not pin the output.
So I ran both models four times and I report the mean of all four:

| Test run | Base | Trained |
| --- | --- | --- |
| 1, uncut corpus | 0.2394 | 0.2227 |
| 2, uncut corpus | 0.2302 | 0.2244 |
| 3, public copy | 0.2307 | 0.2279 |
| 4, public copy | 0.2328 | 0.2228 |

The public copy is the dataset linked above, where each document is cut to 12,000 characters. It
scores about the same as the uncut one.

The honest read: the trained model is 0.009 better on test, with a standard error of 0.013 and a
95% bootstrap interval from -0.035 to +0.016. That is inside the noise. On validation it is 0.034
better (-0.071 to +0.001) and over all 203 questions 0.017 better (-0.039 to +0.004). It points the
same way everywhere but I can't call it proven. What is solid is that the trained model answers: 3
of 1,644 test runs had no parsed answer, against 199 for the base model.

The gain that is there comes from calibration. After the third stage about 70% of answers sit
between 0.3 and 0.5, and the mean answer is 0.42 where 39% of test questions resolved yes. The
model did not get better at telling questions apart. The map's slope of 0.31 says its confidence
carried about a third of the information it claimed. I did not make a run of the trained model
without search.

The blend is the result I trust most. It scores 0.2094 on test against 0.2226 for the market alone,
0.013 better with a 95% bootstrap interval of -0.026 to -0.001. On validation, where the weight was
fitted, it scores 0.2120 against 0.2189. So the model adds a bit of information the price does not
have, even though on its own it only ties the price.

### Things I tried that did not work

After the calibrated model was scored I tried three other training targets, one run each. All were
worse on validation so I dropped them:

- Teacher episodes passed through a map of their own, with no RL after: 0.2371 on validation but 22%
  of runs unanswered, and 0.2427 on test.
- The model's answers mixed half and half with the market price: 0.2649 on validation.
- The market price itself as the target: 0.2792 on validation, 0.2316 on test.

Training toward the market price made the model confident again without giving it what the market
knows. Lesson learnt.

### The earlier model and later dated documents

My first version looked better than it was. I trained it before the corpus dropped documents that
name a later date, on 280 SFT episodes that I picked for a Brier score of at most 0.2, with the
White Circle policy as a second reward term. On the unfiltered test corpus it scored 0.2306 against
0.2363 for the base model. Then I split the test questions and all of that edge came from the 41
questions that had a later dated document, where it scored 0.1822 against 0.2165. On the other 96
it was worse, 0.2513 against 0.2448. It was reading the answer, basically. I threw it away, added
the date filter and stopped picking episodes by score. With those documents removed, in the first
run the submitted model scores 0.2186 on the same 41 questions and the base model 0.2136, and on
the other 96 they score 0.2245 and 0.2504.

### Validation

Same settings on the 66 validation questions.

| Forecast | Strict Brier | All seeds averaged | Runs with no parsed answer |
| --- | --- | --- | --- |
| Base model, 2 runs | 0.2724 | 0.2735 | 26.0% |
| After RL, before calibration, 1 run | 0.2648 | 0.2586 | 0.0% |
| Trained model, 2 runs | 0.2387 | 0.2358 | 0.0% |
| Market price alone | | 0.2189 | |
| Always 0.5 | | 0.2500 | |

The two runs gave 0.2705 and 0.2744 for the base model and 0.2386 and 0.2388 for the trained one.
The trained model's mean forecast is 0.42 where 47% of the questions resolved yes.

### One fix to the test split

I corrected the test split on December 7. A market that resolves early usually resolves YES, and my
first split kept such markets even when their scheduled end was after December 1, while markets
still open were left out. That pushed the YES rate up. I dropped those questions, which took the
split from 180 to 137, and the prompt now shows the scheduled close date. Every number on this page
is on the corrected split.

### Reading the tabs

The Results tab shows valid only Brier, strict Brier, format failures, log loss, ECE and how many
questions had an empty corpus. Scores clamp probabilities to [0.01, 0.99]. Market rows marked
"Matched" cover only the questions that run answered, so they differ between runs. Reliability plots
show one seed at a time. In the Trajectories tab each `read` result is cut to 400 characters, so no
full article is republished here.

## Reproduce

One command scores the trained model in the `halo:vllm-0.32.0` image. It downloads the questions
and the corpus, serves the model, runs three seeds on the test split and stops the server. It took
about 9 minutes on one H200.

```bash
DATA_REPO=rawace/forecaster-polymarket-news LORA_PATH=rawace/gemma-4-26b-a4b-forecaster-lora SERVED_NAME=forecaster MAX_LORA_RANK=64 bash forecaster/eval/reproduce.sh --no-final-nudge --no-thinking --max-tool-calls-per-turn 2 --max-tokens 2048
```

Leave out `LORA_PATH`, `SERVED_NAME` and `MAX_LORA_RANK` and it scores the base model. `SPLIT=val`
picks validation. Expect the mean to move by up to 0.009 between runs, see above. Then the blend,
and exporting a run into this site:

```bash
python3 -m forecaster.eval.blend --run-dir "$RUN" --questions "$QUESTIONS" --fit-run-dir "$VAL_RUN" --fit-questions "$VAL_QUESTIONS"
python3 -m forecaster.space.public_results --run-dir "$RUN" --name forecaster-calibrated --role SFT
```

The training commands for all three stages are in `finetune.command` of
`competition/submission.yaml`. Training and evals ran on HuggingFace Jobs with H200 GPUs: one for
each SFT stage and each eval, two for RL. The eval code needs only the Python standard library.

To build this site locally:

```bash
python3 -m pip install markdown-it-py
python3 -m forecaster.space.site --out /tmp/forecaster-site
python3 -m http.server --directory /tmp/forecaster-site
```

It reads the exported runs under `results/` and the ledger under `fresh/`. The page fetches
trajectory files, so open it through a web server and not as a file.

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

## Third-party materials

The base model is Google's `google/gemma-4-26B-A4B-it`. Halo 1.3.0 does the training, and my RL
config is adapted from Halo's Gemma 4 environmental GRPO example. markdown-it-py renders this page.
Teacher episodes came from `zai-org/GLM-5.4`. Every question and market price is from Polymarket.
The RL and eval corpora hold 1,736 documents found through Tavily and 426 through Firecrawl; the
teacher corpus also used GDELT. The news text belongs to its publishers; trajectories here quote
search snippets and short excerpts with their source urls. I used coding agents (Claude Code and
Codex) for a lot of the code and the experiment runs.

## Platforms used

| Platform | What ran there | How much |
| --- | --- | --- |
| Hugging Face | Jobs for SFT, RL and every eval on H200 GPUs; the model, the dataset and this Space | About $235 of Jobs in total. The submitted model's stages took 28 minutes (first SFT), 3.8 hours on two H200s (RL), 35 minutes (the model's own episodes) and 59 minutes (last SFT). The rest went to earlier training runs, the three variants I dropped and the evals |
| Firecrawl | Search for dated news documents, and the corpus of each live forecast | 426 of the 2,162 documents in the RL and eval corpora. I did not tally the credits |
| Nebius Token Factory | Teacher episodes with `zai-org/GLM-5.4` and search query generation | 842 teacher episodes. I did not tally the spend |
| OpenRouter | Evidence audits of teacher episodes | 200 sampled episodes audited. I did not tally the spend |
| White Circle | Halo for all training, and a leakage policy checked on the saved test answers | 772 answers of the first test runs checked at one request a second: 4 of the trained model's 410 flagged and 3 of the base model's 362. In my earlier RL run I used the policy as a reward term, but the rate limit meant it only gave a verdict for 54% of episodes, so the submitted run does not use it |

Tavily, which is not a partner platform, supplied the other 1,736 corpus documents.

## Limits

The edge over the base model is within noise, on test, on validation and on both together. I picked
the submitted model among four on validation after all of them had been scored on test, so the test
number is not one blind run. The gain is calibration only. The model is no better than the base
model at telling questions apart, and in the first run it was slightly worse on the 41 test
questions that once had a later dated document.

The date filter drops a document that names a full date after the forecast date: 51 of 347 test
documents, 21 of 149 validation documents and 201 of 1,939 training documents. It can't catch a
later event described without a date. Before the filter, a manual check of the test corpus found
text about later events in roughly 5 to 8% of documents, mostly sidebars and related story links.
The filter leaves 4 test, 5 validation and 2 train questions with no documents at all. Also 25 of
the 137 test questions have a forecast date before the last train question resolved, and 36 of 66
on validation.

The calibration map and the blend weight were fitted on 405 train and 66 validation questions,
which is not a lot. Every question is from Polymarket, and the test set covers two months. This
site shows saved runs and does no inference or live search. I did not measure whether the adapter
hurts the model on other tasks.
