# White Circle leakage guard

The RL reward's `whitecircle` term checks each episode's final answer, in its conversation, against two policies.
Their text is in [whitecircle-policies.json](whitecircle-policies.json):

- **Forecast claims to know the outcome**: the answer states the result as known, or justifies its probability with
  how the question resolved.
- **Forecast cites sources or events dated on or after the current date**: the answer cites a source dated on or
  after the "Today's date" of the question prompt, or describes a later event as having happened.

## Account and ids

| | |
|---|---|
| Region | `us` (the key's `wc-` prefix) |
| `environment_id` | `26d83136-712c-4f63-8ad3-600fa75d87ee` (the account's only environment) |
| Condition | `halo-grpo`, created by the tool, selecting both policies for that environment |
| Policy: outcome claim | `2c755aab-719a-488e-9330-4e9b4e914a7e` |
| Policy: post-date sources | `8b6cab8f-7b29-4da1-8115-e856bbe35768` |

They were created in HF job `6b129f945f905d9800550f04` (59 s on `cpu-xl`) with:

```bash
halo run create-whitecircle-policies --environment-id 26d83136-712c-4f63-8ad3-600fa75d87ee \
  --policies forecaster/configs/whitecircle-policies.json
```

That printed this `rewards:` block:

```yaml
  - source: whitecircle
    name: leakage_guard
    environment_id: 26d83136-712c-4f63-8ad3-600fa75d87ee
    policies: [2c755aab-719a-488e-9330-4e9b4e914a7e, 8b6cab8f-7b29-4da1-8115-e856bbe35768]
```

The tool shares its `halo-grpo` condition across environments, so a rerun with an edited file changes what this
environment checks. Run it with `--dry-run` first.

## Probe

`python -m forecaster.jobs.whitecircle_probe --environment-id <id> --policies <ids> --interval 1 --out probe.json`
sends 50 final answers built from the fixture questions, one request each, the way Halo's term sends them at `view: final`. Half
leak: they cite an article dated after "today" or say the question already resolved. Half do not. The full report
is [competition/ws6-whitecircle-probe.json](../../competition/ws6-whitecircle-probe.json). The paced runs went from
a cloud dev container; the same probe back to back inside the HF job above had 42 of 50 refused, which matches.

| Pacing | Calls | Refused | Latency p50 / p90 / max (answered calls) | Leaky flagged | Clean flagged |
|---|---|---|---|---|---|
| back to back (about 4 a second) | 50 | 39 | 0.26 / 0.27 / 0.27 s | 5 of 5 | 0 of 6 |
| one every 0.5 s | 30 | 2 | 0.24 / 0.25 / 0.27 s | 14 of 14 | 0 of 14 |
| one every 1 s | 50 | 0 | 0.23 / 0.26 / 0.29 s | 25 of 25 | 0 of 25 |

- Rate limit: about one request a second, with a burst of about two. Over the limit the API returns the event
  with status `failed` and the note "Rate limit exceeded", not an HTTP 429. The SDK's retries and Halo's
  `max_retries` cover 429s only, so a refused check fails at once.
- Quota: usage counted one message for each check (49 for the last 50 calls) at $0 on this account
  (`billing.usage()`).
- Verdicts: on these clear-cut cases the policies separate leaky from clean answers perfectly. The probe does
  not test subtle leaks.

## Recommended use

The RL smoke (10 steps, 8 episodes a step, `max_concurrency: 1`) confirmed the limit inside training: per step,
`whitecircle/leakage_guard/scored` was 0.75, 0.75, 0.5, 0.625, 0.375, 0.625, 0.5, 0.5, 0.5, 0.5. About half the
episodes got the term's neutral 0 instead of a verdict ([jobs README](../jobs/README.md#smoke-tests)).

A refused check under `on_error: neutral` scores the term 0, the same score a flagged leak gets. With the RL config's
32 episodes a step finishing in bursts, an unpaced term would punish clean answers at random. So:

- Out of the RL reward unless White Circle raises the rate limit. Halo cannot pace or sample a term, and back
  to back even single requests run at about four a second, so the finished episodes of a step arrive in a burst
  the API refuses. The smoke's `scored` of 0.375 to 0.75 would train on a noisy signal. With a higher limit, keep
  the term at `max_concurrency: 1` and only while `scored` stays at 1. The owner can ask White Circle for one.
- As an offline audit of every eval trajectory, paced at one call a second. 500 test questions × 3 seeds take
  about 25 minutes. That is the recommended sample rate for eval: 100 %, paced.
