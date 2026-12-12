---
pretty_name: Agentic forecaster data
license: other
task_categories:
- text-generation
tags:
- forecasting
- tool-use
- halo-competition
---

# Agentic forecaster data

Questions, news corpora and training episodes for a search-using forecaster, made for the White Circle
Halo Competition (track `ft-gemma`). The model trained on them is a LoRA adapter for
`google/gemma-4-26B-A4B-it`, [`rawace/gemma-4-26b-a4b-forecaster-lora`](https://huggingface.co/rawace/gemma-4-26b-a4b-forecaster-lora).

## Files

| Path | Rows | What it holds |
| --- | --- | --- |
| `questions/train.jsonl` | 405 | Resolved Polymarket yes/no markets, resolved before September 2026 |
| `questions/val.jsonl` | 66 | Markets resolved in September 2026 |
| `questions/test.jsonl` | 137 | Markets resolved from October 1 to December 1, 2026 |
| `corpus/train.jsonl` | 1,738 | News documents for the train questions |
| `corpus/val.jsonl` | 128 | News documents for the validation questions |
| `corpus/test.jsonl` | 296 | News documents for the test questions |
| `sft/sft.jsonl` | 1,555 | The trained model's own episodes with calibrated answers, used for the last SFT stage |
| `sft/selected_trajectories.jsonl` | 1,555 | The same episodes with probability, outcome and Brier score |
| `sft_teacher/sft.jsonl` | 433 | Teacher episodes used for the first SFT stage |
| `sft_teacher/selected_trajectories.jsonl` | 433 | The same episodes with probability, outcome and Brier score |

A question row has the market's title, resolution criteria, dates, outcome and the market price at
the forecast date. A corpus row has `question_id`, `url`, `title`, `published_date`, `provider` and
`text`. A document is in a corpus only when its publication date is before the question's forecast
date and its title and text name no date after it.

## How it was built

Questions come from Polymarket and are split by resolution date; markets for one event stay in one
split. Documents were found through Tavily, Firecrawl and GDELT. The SFT episodes were written by
`zai-org/GLM-5.4` on Nebius Token Factory running the agent loop on train questions. An episode was
kept when its answer parsed, it was shown no document naming a later date and its answer was within
0.25 of the market price, at most two episodes a question; its Brier score played no part. The 433
episodes cover 256 questions. RL trained on `questions/train.jsonl` and `corpus/train.jsonl`.

The model after RL then answered each train question four times, 1,620 episodes. One map from
answer to resolution rate, `sigmoid(0.02 + 0.31 * logit(p))`, was fitted on all of them, and the
final probability of each episode in `sft/` is the model's own answer passed through it. The map
has two parameters, so an episode's target follows what the episode said and how such answers
resolved on average, not its own outcome. Cutting the majority outcome to within 10% of the other
left 1,555 episodes on 402 questions.

No SFT episode and no RL question is in the validation or test split, and the export refuses to run
otherwise.

## Limits

- Each document's `text` is cut to 12,000 characters, the most the agent's `read` tool returns, so
  search can rank results a little differently than on the uncut text. Two of the four reported
  test runs used this copy and two the uncut text; the scores of the two kinds overlap.
- The text filter looks for full dates, such as "March 3, 2026" or "2026-03-03", that fall after the
  forecast date and no later than December 6, 2026, the day the documents were fetched. It dropped
  201 of 1,939 train documents, 21 of 149 validation documents and 51 of 347 test documents. It does
  not catch a later event described without a date. Before the filter, a manual check found text
  about later events in roughly 5 to 8% of test documents, mostly sidebars and related-story links.
- After the filter, 2 train, 5 validation and 4 test questions have no documents.
- Of the test questions, 25 of 137 have a forecast date before the last train question resolved; on
  validation it is 36 of 66.

## Rights

The question fields come from Polymarket. Document text was written by the publishers named in each
`url` and stays theirs; it is included as excerpts for research on forecasting. The split
assignments, episodes and code-generated fields are released under CC BY 4.0.
