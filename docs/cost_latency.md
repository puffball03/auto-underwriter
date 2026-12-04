# Cost and latency analysis (Part 4)

**Verdict.** The pipeline meets the real-time target: end-to-end p95 is **7.6 s** against a
15 s budget, with about 2× headroom, on every path. Cost is **$0.0067 per case** on average
(max $0.0100), about 7× under the $0.05 aim. Overnight batch is also viable and cheap, at about
$6.70 per 1,000 cases, with throughput set by the Foundry deployment's rate limits, not by the
pipeline. The case for real time holds for the healthy path only: a case whose model calls
really time out takes longer than 15 s, and it ends as a refer to a human anyway (see
"What the numbers do not cover").

**Budgets, set in the design plan before anything was measured.**

| Use case | Latency target | Cost target | Why |
| --- | --- | --- | --- |
| Real-time quote flow | p95 under 15 s end to end | aim under $0.05 a case | the applicant is waiting on a quote page |
| Overnight batch | no latency limit | same per-case cost | throughput is bound by Foundry rate limits |

## Method

- **Runs.** 24 live runs against Claude on Microsoft Foundry through LiteLLM:
  - the 8 non-fault paths (APP-0001 to 0006, 0008 and 0009), 3 rounds each, run one at a time;
  - APP-0008 ran with its catalog fault (`risk_scoring:timeout:APP-0008:once`), to show the
    retry;
  - models: Claude Haiku 5.5 (intake and enrichment) and Claude Sonnet 5.5 (risk scoring and
    recommendation).
- **Run window.** 2026-12-04 04:20:59 to 04:24:28 UTC. Nothing else called the deployment in
  that window.
- **Outcomes.** All 24 runs reached their catalog outcome. The only retries were APP-0008's
  injected ones, and no real call timed out.
- **Data.** The course-format traces and terminal summaries are in `traces/part4/run-{1,2,3}/`.
  Every table below is generated from them by `uv run python scripts/cost_latency.py`. Its
  percentile and wall-time helpers are unit-tested in `tests/unit/tracing/test_latency.py`.
- **End-to-end time.** A case's wall time runs from its first agent's start to its last agent's
  end. It includes graph overhead and the SQLite upserts between agents, but not Python start-up.
- **Percentiles.** Linear interpolation between ranks (NumPy's default). The samples are small (9
  approve, 6 deny and 9 refer runs), so p95 sits close to the maximum. Read p95 here as "the
  slowest run we saw", not as a stable tail estimate.
- **Paths.**
  - approve: APP-0001, 0006, 0008;
  - deny: APP-0002, 0003;
  - refer: APP-0004, 0005, 0009.
- **Cost.** Ours comes from `config/pricing.yaml`: Anthropic standard rates as of 2026-12-03,
  Haiku 5.5 at $0.10 / $0.50 and Sonnet 5.5 at $2 / $10 per million input / output tokens.
  Foundry bills at these rates through the Azure Marketplace.

## Latency

### End-to-end latency by path

| Path | Runs | p50 (s) | p95 (s) | max (s) |
| --- | ---: | ---: | ---: | ---: |
| approve | 9 | 6.22 | 6.82 | 6.93 |
| deny | 6 | 5.44 | 6.13 | 6.21 |
| refer | 9 | 7.39 | 7.60 | 7.61 |
| all | 24 | 6.16 | 7.59 | 7.61 |

The deny path is fastest because risk scoring is skipped. The refer path is slowest because
recommendation also writes the reviewer summary over the checklist.

APP-0009 (missing VIN) is the exception among refers. It stops after intake, so it is quick,
but its two refer-path siblings dominate the refer p95.

### Per-agent latency by path

| Path | Step | Runs | p50 (ms) | p95 (ms) | max (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| approve | intake | 9 | 2,590 | 2,932 | 2,950 |
| approve | enrichment | 9 | 308 | 1,113 | 1,116 |
| approve | eligibility | 9 | 0 | 0 | 0 |
| approve | risk_assessment | 9 | 1,681 | 2,124 | 2,228 |
| approve | recommendation | 9 | 1,688 | 1,937 | 2,036 |
| deny | intake | 6 | 2,106 | 2,758 | 2,778 |
| deny | enrichment | 6 | 1,298 | 1,410 | 1,426 |
| deny | eligibility | 6 | 0 | 0 | 0 |
| deny | risk_assessment | 0 | not run | not run | not run |
| deny | recommendation | 6 | 2,066 | 2,321 | 2,389 |
| refer | intake | 9 | 1,670 | 2,675 | 2,757 |
| refer | enrichment | 6 | 1,171 | 1,409 | 1,442 |
| refer | eligibility | 6 | 0 | 0 | 0 |
| refer | risk_assessment | 6 | 1,889 | 1,984 | 2,000 |
| refer | recommendation | 9 | 2,771 | 3,289 | 3,461 |

- **Enrichment** costs about 300 ms when there is nothing to map. The three lookups run in
  parallel, each with about 300 ms of simulated latency. APP-0001 and 0008 have clean records,
  so no LLM call is made. With descriptions to map, a Haiku call takes the step to 1.1 to
  1.4 s.
- **Eligibility** is pure code and takes under a millisecond.
- **Refer runs** of enrichment, eligibility and risk scoring number 6, not 9, because APP-0009
  stops after intake.

### Critical path (approve cases)

The pipeline is a straight line (intake, then enrichment, eligibility, risk scoring and
recommendation), so the critical path is the whole chain. These are the shares of the mean
approve case:

| Step | Mean (ms) | Share of the case |
| --- | ---: | ---: |
| intake | 2,246 | 36% |
| enrichment | 569 | 9% |
| eligibility | 0 | 0% |
| risk_assessment | 1,789 | 29% |
| recommendation | 1,650 | 26% |
| whole case (wall) | 6,269 | 100% |

The three model calls take over 90% of the time.

Intake, a Haiku call over the full raw form, is the biggest single step. It is the first place
to cut if the budget tightens, for example by sending only the fields that need normalizing.

Risk scoring and recommendation cannot overlap, because the recommendation explains the risk
result.

### LLM call time against its timeout

Each figure is the duration of the successful attempt, against that step's call timeout:

| Step | Calls | p50 (ms) | p95 (ms) | max (ms) | Timeout (ms) | max / timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| intake | 24 | 1,744 | 2,885 | 2,950 | 5,000 | 59% |
| enrichment | 15 | 809 | 1,123 | 1,134 | 5,000 | 23% |
| risk_assessment | 15 | 1,686 | 1,977 | 1,999 | 8,000 | 25% |
| recommendation | 24 | 2,067 | 3,010 | 3,461 | 8,000 | 43% |

The 5 s extraction timeout was flagged as tight after the first-ever live intake timed out
three times on 2026-12-03. In these 24 runs the slowest intake call used 59% of it, and none
timed out. That first failure looks like a cold deployment rather than normal latency, so the
timeout stays at 5 s.

If cold starts matter in production, the cheaper fix is a warm-up call when the service starts,
rather than a longer timeout on every call.

## Cost

### Tokens and cost per case

These are means over 3 runs. "Ours" uses `pricing.yaml`; "LiteLLM" is the `litellm_cost_usd`
figure LiteLLM reports.

| Case | Path | Tokens (mean) | Ours (mean) | LiteLLM (mean) | Wall p50 (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| APP-0001 | approve | 5,203 | $0.007180 | $0.007180 | 6.31 |
| APP-0002 | deny | 4,955 | $0.004171 | $0.004171 | 5.14 |
| APP-0003 | deny | 5,344 | $0.004000 | $0.004000 | 5.90 |
| APP-0004 | refer | 6,279 | $0.009785 | $0.009785 | 7.39 |
| APP-0005 | refer | 6,571 | $0.009025 | $0.009025 | 7.58 |
| APP-0006 | approve | 6,052 | $0.007306 | $0.007306 | 5.96 |
| APP-0008 | approve | 5,132 | $0.007034 | $0.007034 | 6.43 |
| APP-0009 | refer | 4,019 | $0.004871 | $0.004871 | 5.29 |

Over all 24 runs a case uses 5,444 tokens and costs $0.0067 on average, with a maximum of
$0.0100.

Sonnet does about a third of the token work (33%) but costs 92% of the money. It is priced 20×
Haiku per token, and each case makes two Sonnet calls. Denies are cheapest because they skip
the Sonnet risk call.

### Retry cost: APP-0008 vs APP-0001

| Case | Risk attempts | Risk step p50 (ms) | Tokens (mean) | Cost (mean) |
| --- | ---: | ---: | ---: | ---: |
| APP-0001 | 1 | 1,648 | 5,203 | $0.007180 |
| APP-0008 | 2 | 1,889 | 5,132 | $0.007034 |

The injected timeout fails before the request is sent, so the failed attempt used no tokens
(about 2 ms). In this demo the retry costs time, not money:

- the backoff before attempt 2 was 244, 310 and 35 ms across the three runs, from jittered
  exponential backoff;
- the risk step's p50 rose by about 240 ms;
- the small cost difference between the two cases is ordinary variation in output length, not
  the retry.

A real timeout would be different. The request reaches Foundry, so the provider may still bill
for the tokens it processed before the client gave up. The worst case is a full risk call
billed per attempt, about $0.0036 each, or $0.011 for three attempts. Even that keeps a case
well under the $0.05 aim.

### Cost comparison: ours vs LiteLLM

Tokens per model in the run window, from the traces:

| Model | Input tokens | Output tokens | Ours (pricing.yaml) |
| --- | ---: | ---: | ---: |
| claude-haiku-5-5 | 76,098 | 10,923 | $0.013071 |
| claude-sonnet-5-5 | 36,177 | 7,469 | $0.147044 |
| total | 112,275 | 18,392 | $0.160115 |

| Source | Total for the 24 runs | vs ours |
| --- | ---: | ---: |
| Ours (`pricing.yaml`) | $0.160115 | (source of truth) |
| LiteLLM-reported (`litellm_cost_usd`) | $0.160115 | +0.000000 |

Both figures come from the token counts in the API responses, so the comparison checks the
price tables, not the token counts. A check against Foundry's own billing meter was left out of
scope: the built-in cost logging and LiteLLM's figure are the two sources this analysis uses.

LiteLLM's figure is exactly ours on every call. There are two reasons:

- LiteLLM 1.110.0's price map lists `claude-haiku-5-5` and `claude-sonnet-5-5` at Anthropic's
  standard rates;
- Foundry reports the bare model names, which match the map's keys.

This would not survive a deployment with a custom name. LiteLLM would then return no price
(`null`), which is why `pricing.yaml` stays the source of truth. LiteLLM also has no notion of
a US Data Zone Standard deployment's 1.1× multiplier, so it would under-report by 10% for one.

## Verdicts

**Real time: suitable.**

- Measured at p95, not the mean, end-to-end latency is 7.6 s overall. Per path it is 6.8 s
  (approve), 6.1 s (deny) and 7.6 s (refer), all well under the 15 s budget.
- The slowest of the 24 runs took 7.6 s.
- The headroom of about 2× absorbs one ordinary retry. An injected retry added about 240 ms;
  a real one would add the backoff plus a second call of about 2 s.
- With the small sample, the p95 here is close to a maximum. A production decision should rest
  on a larger load test, with the concurrency the quote flow would really see.

**Overnight batch: suitable, and the cheaper fit if no one is waiting.**

- At $0.0067 a case, 1,000 cases cost about $6.70, and the price does not depend on latency.
- One worker clears about 580 cases an hour (6.2 s each). Batch throughput scales with parallel
  workers until the deployment's tokens-per-minute quota is reached. At about 5,400 tokens a
  case, that is roughly the quota ÷ 5,400 cases per minute, so a nightly run of a few thousand
  applications finishes in minutes, given a modest quota.
- Batch can also give each case a longer timeout and budget than a waiting applicant could
  bear. Anthropic's Message Batches API halves token prices where the platform offers it; it is
  not used here.

## What the numbers do not cover

- **Real failures.**
  - The always-timeout case (APP-0007) is a deliberate failure demo, not a non-fault path, so
    it is left out.
  - Its injected timeouts are instant. With real 8 s timeouts, three risk attempts plus backoff
    would take about 25 s or more, past the 15 s target, before the case refers to a human. The
    60 s case budget caps the worst case.
- **Load.** Runs were sequential with no concurrent traffic, so rate limiting and queueing at
  the deployment are not reflected.
- **Cold starts.** As noted under the timeouts, the very first call to an idle deployment can be
  much slower.
