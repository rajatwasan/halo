# Corpus builder

Run the builder from the repository root with Python 3.12 and the dependencies in
`forecaster/requirements-data.txt`. It reads `Question` JSONL and writes `Doc` JSONL plus a sibling
`.stats.json` report. Existing output files are protected against accidental replacement.

Set `NEBIUS_BASE_URL`, `NEBIUS_API_KEY`, and `QUERY_MODEL` for query generation and leakage audits.
Firecrawl also requires `FIRECRAWL_API_KEY`. Keys come from the environment and must stay out of files.

Use the real WS1 split files in this order:

```sh
FIRECRAWL_CREDIT_CAP=2000 python3 -m forecaster.data.corpus.build \
  --questions data/questions/test.jsonl --out data/corpus/test.jsonl --provider firecrawl
FIRECRAWL_CREDIT_CAP=2000 python3 -m forecaster.data.corpus.build \
  --questions data/questions/val.jsonl --out data/corpus/val.jsonl --provider firecrawl
python3 -m forecaster.data.corpus.build \
  --questions data/questions/train.jsonl --out data/corpus/train.jsonl --provider gdelt
```

`--max-docs` defaults to 30 and `--queries-per-q` to 4. Firecrawl searches a 90-day date range ending
the day before the forecast date and scrapes at most five results per query. GDELT uses the same
window and extracts article text with trafilatura. The provider and builder both drop undated docs
and dates on or after the cutoff. Explicit modification dates also count toward the date guard.

Every val, test, and fresh document receives an LLM leakage audit. A deterministic sample of about
10% of train docs is audited. Audits preserve full text and split requests by document count and
serialized size. An oversized document or malformed verdict stops the run with a checkpoint.

Firecrawl reserves two credits per search and one per basic-proxy scrape before sending requests.
Higher reported charges increase the count. Failed or timed-out requests keep their reservation.
Budget exhaustion writes the audited partial corpus and its report; other failures checkpoint and
raise. Review `credits_used`, `n_completed`, `docs_per_question`, `empty_corpus_pct`, `splits`, and
`audited_examples` before using the corpus. Unprocessed questions count as empty. The report's
`complete` status means collection finished; check the empty percentage separately.

The credit cap applies to one invocation. Add the reports across all invocations and retries to
keep total WS2 Firecrawl usage at or below 6,000 credits. Do not rerun billable requests without
subtracting previous spending from that budget. Live provider billing and payload compatibility
still need verification against the service before production collection.

Network access must permit `api.firecrawl.dev`, `api.gdeltproject.org`, the host in
`NEBIUS_BASE_URL`, and the publishers returned by GDELT. Historical GDELT availability must also be
checked for the requested dates. The fixture questions are synthetic test inputs and cannot stand
in for the production splits. This command does not upload or publish anything.
