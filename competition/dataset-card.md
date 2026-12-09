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
`google/gemma-4-26B-A4B-it`.

## Files

| Path | Rows | What it holds |
| --- | --- | --- |
| `questions/train.jsonl` | 405 | Resolved Polymarket yes/no markets, resolved before September 2026 |
| `questions/val.jsonl` | 66 | Markets resolved in September 2026 |
| `questions/test.jsonl` | 137 | Markets resolved from October 1 to December 1, 2026 |
| `corpus/train.jsonl` | 1,939 | News documents for the train questions |
| `corpus/val.jsonl` | 149 | News documents for the validation questions |
| `corpus/test.jsonl` | 347 | News documents for the test questions |
| `sft/sft.jsonl` | 280 | Teacher episodes used for supervised fine-tuning |
| `sft/selected_trajectories.jsonl` | 280 | The same episodes with probability, outcome and Brier score |

A question row has the market's title, resolution criteria, dates, outcome and the market price at
the forecast date. A corpus row has `question_id`, `url`, `title`, `published_date`, `provider` and
`text`. A document is offered to the agent only when its publication date is before the question's
forecast date.

## How it was built

Questions come from Polymarket and are split by resolution date; markets for one event stay in one
split. Documents were found through Tavily, Firecrawl and GDELT. The SFT episodes were written by
`zai-org/GLM-5.4` on Nebius Token Factory running the agent loop on train questions; an episode was
kept when its answer parsed and scored a Brier of at most 0.2. RL trained on `questions/train.jsonl`
and `corpus/train.jsonl`. No SFT episode and no RL question is in the validation or test split, and
the export refuses to run otherwise.

## Limits

- Each document's `text` is cut to 12,000 characters, the most the agent's `read` tool returns. The
  reported scores were measured with search over the uncut text, so a rerun on this copy can rank
  search results a little differently.
- The date filter reads publication dates, not text. A search for dates finds one on or after the
  forecast date in about 15% of test documents and 10% of training documents; some are scheduled
  events and some are text added to the page later. A manual check found text about later events in
  roughly 5 to 8% of test documents, mostly sidebars and related-story links, and in two train
  documents that three SFT episodes read.
- Of the test questions, 25 of 137 have a forecast date before the last train question resolved; on
  validation it is 36 of 66.
- Seven questions behind SFT episodes are in none of the three splits. They were in an earlier test
  split and were dropped from it on December 7.

## Rights

The question fields come from Polymarket. Document text was written by the publishers named in each
`url` and stays theirs; it is included as excerpts for research on forecasting. The split
assignments, episodes and code-generated fields are released under CC BY 4.0.
