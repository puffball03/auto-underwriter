# NJ Auto Underwriting Pipeline: Design and Implementation Plan

Dec 1, 2026 (revised Dec 2, 2026: tracing moved to LangGraph's built-in OTel export) · @Natalie King

## Overview

A four-agent LangGraph pipeline underwrites New Jersey personal auto applications and returns approve, deny or refer plus a risk tier, with every step traced, budgeted and safe to fail. It is the Week 8 lab (Multi-Agent Underwriting Pipeline), built solo. Due Friday, Dec 4, 5:00pm.

- **In scope:** new business only, 1 vehicle, up to 2 drivers, NJ rules (illustrative, not an actual rate filing).
- **Outputs:** decision (approve / deny / refer), tier (preferred / standard / nonstandard, none on deny), risk score 0 to 1 (none on deny), reason codes, rationale, reviewer checklist on refer.
- **Out of scope:** premiums and pricing, renewals and policy changes, multi-vehicle households, live production data.
- **Stack:** Python 3.12, LangGraph, LiteLLM (SDK + Router) on Microsoft Foundry (Claude Haiku 5.5 for extraction, Claude Sonnet 5.5 for reasoning), OpenTelemetry via LangGraph's built-in tracing (langsmith SDK in OTel-only mode, no LangSmith account), SQLite, pytest, GitHub Actions on a private repo.
- **Guiding principle:** the LLM reasons and explains; deterministic code decides anything legal or numeric. No model output can move a case across the eligibility line, and no model output chooses the outcome.
- **Stretch goals** (built only after the UW-29 failure demo is green, in this order): PII redaction, extraction fallback model, pyright strict, checkpointer resume, 85% coverage gate. Until then pyright runs in basic mode and coverage is reported, not gated.

## Part 1: State and memory decision

**Decision: a shared state store.** The case record is one row in the `cases` table of `SqliteCaseRepository`, upserted by each node adapter after its agent returns. LangGraph's typed state (Pydantic models) is only the runtime copy of that record. Each agent reads only its declared slice and writes only its declared output.

Why a shared store over message passing:

1. **Auditability.** Underwriting decisions must be explainable after the fact; one record holds every intermediate result.
2. **Partial results survive failure.** If risk scoring fails, intake and enrichment remain on the record for the human reviewer. With pure message passing they would be lost.
3. **Conditional routing.** Escalation, skip and refer edges read flags (errors, eligibility) from state instead of threading them through every message.

A persisted record also makes resuming a failed case possible without re-paying for completed LLM calls; that is listed as future work, not relied on here.

The main risk of a shared store, agents silently depending on fields they should not touch, is controlled by explicit contracts. Agents are plain functions over typed inputs and outputs; LangGraph nodes are thin adapters that select the slice.

| Agent | Reads | Writes | LLM role |
| --- | --- | --- | --- |
| intake\_agent | raw\_application | applicant (drivers, vehicle, disclosures), missing\_fields | Haiku normalizes raw string fields into the canonical schema |
| enrichment\_agent | applicant | enrichment (MVR, claims, VIN results, unavailable sources), discrepancies | Haiku normalizes record and disclosure descriptions into canonical event types and explains discrepancies; the discrepancy itself is computed in code |
| eligibility (code, not an agent) | applicant, enrichment | eligibility (points per driver, disqualifiers, eligible flags, guard outcome) | none |
| risk\_scoring\_agent (skipped on deny) | applicant, enrichment, eligibility | risk (base score, adjustment, adjustment\_clamped, final score, tier, factors) | Sonnet explains and adjusts within ±0.05 |
| recommendation\_agent | applicant, eligibility, risk (if any), discrepancies, errors | decision (outcome, tier, reason codes, rationale, reviewer checklist) | Sonnet is given the guard's outcome and writes the rationale explaining it; it never proposes an outcome |

Every node also appends to `errors` and `confidence_deductions` and sets `status`, a single `Status` enum: `in_progress`, `needs_review` (set when an agent fails, before escalation), `completed`. The outcome lives only in `decision.outcome`, so "referred" is never stored twice. On a deny, `tier` and `risk_score` are `None` (the schema makes them `Optional`).

## Domain rules (New Jersey, illustrative)

An eligible person is never denied: NJ bars insurers from refusing an eligible person who meets filed underwriting rules, and a person with 7 or more insurance eligibility points in 3 years is not eligible ([N.J.A.C. 11:3-34](https://regulations.justia.com/states/new-jersey/title-11/chapter-3/subchapter-34/)). Values other than the 7-point threshold and the 5 points for an at-fault accident are simplified for the lab.

**Source of truth for driving history.** Events are the union of MVR records and self-disclosed violations and accidents, deduplicated by date and event type. Omitting an event can never lower an applicant's points. A discrepancy is the deterministic set difference: any MVR or claims event with no matching disclosure. Haiku only maps free-text descriptions onto canonical event types before that comparison and writes the human-readable explanation.

**Eligibility (deterministic code, runs before any reasoning LLM):**

1. Compute insurance eligibility points per driver over the 36 months before the application date, from the deduplicated union of events.
2. Hard disqualifiers: DUI within 36 months, suspended or revoked license.
3. Eligible person (under 7 points, no disqualifier): outcome can only be approve or refer.
4. Not eligible (7 or more points, or any disqualifier): deny with reason codes and a note pointing to the NJ Personal Automobile Insurance Plan. There is no "borderline" exception.
5. Primary eligible, second driver ineligible: refer, `HOUSEHOLD_DRIVER_INELIGIBLE`. Both ineligible: deny.

**Decision precedence** (deterministic, in `decision_policy.py`). The first matching rule sets the outcome; every reason code that applies is kept on the decision, not just the winning one.

1. `MISSING_REQUIRED_FIELD`, any `ESCALATED_*`, or MVR / VIN `not_found`: refer (the data behind any decision cannot be trusted).
2. Ineligible per the eligibility rules: deny. This beats `MATERIAL_DISCREPANCY`, because the records are the stronger evidence; an undisclosed DUI found on the MVR is a deny with both `DISQUALIFIER_DUI` and `MATERIAL_DISCREPANCY`, not a refer.
3. Any remaining refer trigger: refer.
4. Otherwise: approve.

**Points schedule** (`config/nj_points.yaml`):

| Event | Points |
| --- | --- |
| At-fault accident | 5 |
| Reckless driving | 5 |
| Speeding 15+ mph over | 4 |
| Speeding 1 to 14 mph over | 2 |
| Careless driving, failure to yield, improper passing | 2 |
| Non-at-fault accident, comprehensive claim | 0 |
| DUI within 36 months, suspended or revoked license | hard disqualifier |

**Factors, split by decision.** NJ prohibits territory, Law Against Discrimination factors (including sex and age), occupation, education and insurance score in acceptance criteria ([N.J.A.C. 11:3-8.12](https://dspace.njstatelib.org/bitstreams/781ff47b-7d38-477a-bf24-ede262446b49/download)). Credit, occupation and education are excluded from tiering by choice, given the pending bill to ban them ([A1931](https://pub.njleg.gov/Bills/2026/A2000/1931_I1.HTM)).

| Factor | Eligibility | Tier weight |
| --- | --- | --- |
| Insurance eligibility points | primary | 0.40 (points / 7, capped at 1) |
| License status | hard disqualifier | none |
| Years of driving experience | no | 0.20 (under 3 yrs = 1.0, 3 to 7 = 0.5, over 7 = 0) |
| Annual mileage | no | 0.15 (under 7.5k = 0, 7.5k to 15k = 0.5, over 15k = 1.0) |
| Vehicle value band + safety rating | no | 0.15 (lookup) |
| Prior non-at-fault claims | no | 0.05 (count / 3, capped at 1) |
| Territory (garaging ZIP) | prohibited | 0.05 (ZIP band lookup) |
| Sex, age, marital status, credit, occupation, education | excluded | excluded |

**Tier score.** Base score = weighted sum, 0 to 1. Sonnet may adjust by at most ±0.05, naming the factor it relies on. The bound is enforced in the output schema (`Field(ge=-0.05, le=0.05)`); an out-of-bounds response gets one schema-repair retry, and if it is still out of bounds the adjustment is clamped to ±0.05, `adjustment_clamped=true` is recorded, and a 0.10 confidence deduction applies. It never escalates. The final score is clamped to \[0, 1\]. Tiers: preferred under 0.30, standard 0.30 to under 0.60, nonstandard 0.60 and above. Weights live in config and must sum to 1.0. Risk scoring does not run on a deny.

**Confidence and refer triggers.** Confidence starts at 1.0: minus 0.15 per missing optional field, 0.20 per claims `not_found` or `CLAIMS_UNAVAILABLE` (claims service failed after all retries), 0.25 per unresolved discrepancy, 0.10 per clamped adjustment. Refer when any holds:

- confidence under 0.70
- `MATERIAL_DISCREPANCY` (undisclosed violation or accident)
- `HOUSEHOLD_DRIVER_INELIGIBLE`
- MVR or VIN `not_found`
- vehicle value band high (over $80k)
- final score within ±0.03 of a tier cutoff and the driver has 5 to 6 points
- any escalated failure: `ESCALATED_<AGENT>_<ERROR>`

**Reviewer checklist** (built by code in `domain/checklist.py`, one tested template per reason code). Every refer carries: one actionable item per reason code (for example, `MATERIAL_DISCREPANCY`: "Verify undisclosed speeding on 2025-06-14 with applicant"; `CLAIMS_UNAVAILABLE`: "Claims history could not be retrieved; pull manually"), the list of completed steps, and the list of missing data. Sonnet may add a short summary paragraph above the items; it cannot add or remove items.

**Required intake fields** (missing = refer at intake, never guessed): applicant full name, date of birth, address with garaging ZIP, NJ license number, year first licensed; the same driver fields for a listed second driver; VIN, annual mileage estimate, primary use; self-disclosed violations and accidents for 3 years (empty list allowed, missing field not). Optional (lowers confidence): phone, email, ownership, anti-theft devices.

## Architecture

The graph is a fixed workflow with gates, not an autonomous agent loop: in the terms of Anthropic's "Building Effective Agents" guide, prompt chaining with a deterministic gate and one escalation route.

&#91;embedded content: pipeline graph · 4 agents, 1 code gate, escalation, ports\]

Eligibility (highlighted) is plain code between enrichment and risk scoring. When the guard outcome is deny, a conditional edge skips risk scoring (the router span records the deny branch; no risk-scoring span exists) and goes straight to the recommendation agent, which explains the denial. Any LLM node that exhausts its retries drops onto the dashed failure route and ends as a refer.

**Agents are plain functions; nodes are adapters.** Each agent takes typed input plus injected ports and returns typed output, so it is unit-testable with no LangGraph import. Example signature: `intake_agent(raw: RawApplication, llm: LLMClient) -> IntakeResult`. The node adapter selects the state slice, calls the agent through `with_retry`, writes the result to state and upserts the case row, and wraps the agent call in a `@traceable` agent span (the node span itself comes from LangGraph's built-in tracing). `agents/` and `domain/` never import `langsmith`.

**Ports (the adapter pattern).**

```python
class LLMResult(BaseModel):
    parsed: BaseModel; model: str; tokens_in: int; tokens_out: int; latency_ms: float

class LLMClient(Protocol):
    def complete(self, *, role: Literal["extraction", "reasoning"], messages: list[Message],
                 schema: type[T], timeout_s: float) -> LLMResult: ...

class MVRService(Protocol):
    def lookup(self, license_number: str) -> MVRRecord | NotFound: ...   # raises ServiceError

class CaseRepository(Protocol):
    def save(self, case: CaseRecord) -> None: ...   # upsert of the cases row
    def enqueue_referral(self, referral: Referral) -> None: ...
    def record_decision(self, audit: DecisionAudit) -> None: ...
```

| Port | Production adapter | Test adapters |
| --- | --- | --- |
| LLMClient | `LiteLLMClient` (Router, Foundry) | Stub, Spy, Exploding, FaultInjecting |
| MVR / Claims / VIN services | `FixtureEnrichmentService` (JSON fixtures, simulated latency) | Fake with not\_found and ServiceError modes |
| CaseRepository | `SqliteCaseRepository` | `InMemoryCaseRepository` |
| Clock | system clock | `FakeClock` |
| Span exporter | `CourseFormatSpanExporter` | `InMemorySpanExporter` |

**LiteLLM on Foundry.** Agents ask for a logical role; `config/llm_routes.yaml` maps roles to Router model groups. Claude deployments use the `azure_ai/` prefix, with `AZURE_AI_API_KEY` and `AZURE_AI_API_BASE` from env ([LiteLLM docs](https://docs.litellm.ai/docs/providers/azure/azure_anthropic)).

```yaml
model_list:
  - model_name: extraction
    litellm_params: { model: azure_ai/claude-haiku-5-5 }
  - model_name: reasoning
    litellm_params: { model: azure_ai/claude-sonnet-5-5 }
  # stretch: extraction_fallback (third-provider small model deployment)
router_settings:
  num_retries: 0
  # stretch: fallbacks: [{ extraction: [extraction_fallback] }]   # never for reasoning
```

Structured output: the Pydantic schema is passed as `response_format`, and the adapter validates again with `model_validate_json`. Each call is wrapped in `@traceable(run_type="llm")` and reports token usage, `prompt_version` and the model that actually answered (also recorded on the decision audit row). LiteLLM's own reported cost is captured as `litellm_cost_usd` for comparison; LiteLLM's OTel callback stays off. LiteLLM types never leave the adapter.

## Reliability: retry, then escalate

No exception ever escapes the graph: every node catches its own failures after retries, writes a structured error to state, and the graph routes the case to an escalation node that produces a refer. This addresses the 17-point rubric line directly.

**One retry layer, ours.** LiteLLM `num_retries=0` and no Router retries, so one timeout is 3 calls, not 9, and every attempt shows in the trace. LangGraph `RetryPolicy` is not used either, because after its last attempt it raises and fails the run.

`with_retry(fn, policy, clock, sleeper)`:

1. Per-call timeout passed to LiteLLM: 5s for extraction, 8s for reasoning, 3s per enrichment lookup.
2. Retryable: `TimeoutError`, rate limit (429), server errors (5xx), `ServiceError` from enrichment, one schema-repair attempt on `ValidationError`.
3. Not retryable: anything else, including `not_found` (a valid business result).
4. Exponential backoff with full jitter: base 0.5s, cap 4s, max 3 attempts.
5. Case wall budget of 60s, checked before each attempt. If the budget is exhausted mid-retry, the agent fails with its last error as the primary code and `BUDGET_EXCEEDED` as a secondary code (for example `ESCALATED_RISK_SCORING_TIMEOUT` + `BUDGET_EXCEEDED`), so the cause is never hidden behind the budget.
6. Each attempt runs in its own `@traceable` child span (`<agent>.attempt`) carrying `retry.attempt`, `retry.backoff_ms`, `error_type` and error status on failure.
7. Exhausted: raise `AgentFailed(agent, error_type, attempts, last_error, budget_exceeded)`, caught by the node adapter.

**Escalation path.** Node adapter catches `AgentFailed` → appends to `errors`, sets `status = needs_review` → conditional edge → `escalate_to_human` node → decision `refer`, reason `ESCALATED_<AGENT>_<ERROR>`, reviewer checklist listing completed steps and missing data → row in `referral_queue` → `status = completed` → END. The reasoning model has no fallback: a different model must not quietly make the decision.

**Enrichment partial failure.** The three lookups run in parallel (on a `ContextThreadPoolExecutor`, so lookup spans keep their parent) and retry independently, so one failing source never repeats the others. MVR or VIN exhausted: escalate (points and the vehicle depend on them). Claims exhausted: record `CLAIMS_UNAVAILABLE`, apply the 0.20 confidence deduction, add a checklist item, and continue; a clean applicant can still be approved.

**Fault injection.** `FaultInjectingLLMClient` wraps any `LLMClient` and is configured by `FAULT_INJECTION="risk_scoring:timeout:APP-0007:always,risk_scoring:timeout:APP-0008:once"`. Injected faults raise `TimeoutError` immediately instead of sleeping, so the demo is fast and deterministic. The same wrapper exists for enrichment ports. Tests use it directly; the demo script enables it from env.

| Component | Failure | Retryable | Attempts | Timeout | After exhaustion |
| --- | --- | --- | --- | --- | --- |
| intake LLM | timeout, 429, 5xx, schema invalid | yes | 3 | 5s | refer, ESCALATED\_INTAKE\_\* |
| intake validation | required field missing | no | 1 | n/a | refer, MISSING\_REQUIRED\_FIELD |
| MVR / VIN | ServiceError | yes, per lookup | 3 | 3s each | refer, ESCALATED\_ENRICHMENT\_\* |
| claims | ServiceError | yes, per lookup | 3 | 3s each | continue, CLAIMS\_UNAVAILABLE (confidence −0.20, checklist item) |
| MVR / VIN | not\_found | no | 1 | n/a | refer, MVR\_NOT\_FOUND / VIN\_NOT\_FOUND |
| enrichment LLM | timeout, 429, 5xx, schema invalid | yes | 3 | 5s | refer, ESCALATED\_ENRICHMENT\_\* |
| risk scoring LLM | timeout, 429, 5xx, schema invalid | yes | 3, no fallback | 8s | refer, ESCALATED\_RISK\_SCORING\_\* |
| risk scoring LLM | adjustment out of bounds | one repair | 2 | 8s | clamp to ±0.05, adjustment\_clamped, confidence −0.10 |
| recommendation LLM | timeout, 429, 5xx, schema invalid | yes | 3, no fallback | 8s | refer, ESCALATED\_RECOMMENDATION\_\* |
| case wall budget | 60s exceeded | no | n/a | 60s | refer, last agent error + BUDGET\_EXCEEDED |

## Tracing, cost and latency

Spans come from LangGraph's built-in tracing: LangGraph's callbacks feed the langsmith SDK, which in OTel-only mode (`langsmith[otel]`, `tracing_mode="otel"`) turns each run into an OpenTelemetry span. No LangSmith account or API key is used and nothing leaves the machine; our own TracerProvider is registered globally first, so langsmith uses it. Each agent step is exported as a record in the course's trace format, extended with the fields the rubric and an audit need. The seven course fields stay top-level and unchanged so the format is recognizable.

```json
{
  "step": "risk_assessment", "agent": "risk_scoring_agent",
  "input": {"case_id": "APP-0006", "eligibility_points": 4, "eligible": true},
  "output": {"risk_score": 0.68, "tier": "nonstandard", "risk_factors": ["speeding_major", "low_experience", "high_mileage"]},
  "duration_ms": 1840, "tokens_used": 612, "timestamp": "2026-12-03T14:22:03Z",
  "trace_id": "...", "span_id": "...", "parent_span_id": "...",
  "case_id": "APP-0006", "attempt": 1, "attempts_total": 1, "status": "ok", "error_type": null,
  "model": "azure_ai/claude-sonnet-5-5", "tokens_in": 410, "tokens_out": 202,
  "cost_usd": 0.0042, "litellm_cost_usd": 0.0042, "prompt_version": "risk_v1"
}
```

**What a span records.**

- The course record is built from the agent span (`@traceable`, named after the agent, applied in the node adapter): its `input` is the state slice the agent read and its `output` is the typed result it wrote, so the trace reads as a handoff between agents. Prompt and response text go on the LLM span, identified by `prompt_version`.
- Agent-level `tokens_used` and `cost_usd` sum every attempt, failed ones included, because failed attempts are billed. Each attempt span carries its own numbers. APP-0008 versus APP-0001 shows the cost of one retry.
- A node skipped by a conditional edge (risk scoring on a deny) has no span; the router span records the branch, and the summary table prints "risk_scoring: not run (deny)". No synthetic span is fabricated.

**Span tree.**

```text
LangGraph (graph run)                          built-in
├─ intake (node)                               built-in
│  └─ intake_agent                             @traceable, node adapter
│     └─ intake.attempt [1..3]                 @traceable, retry.py
│        └─ llm call (run_type="llm")          @traceable, litellm_client.py
├─ enrichment (node) → enrichment_agent → attempts → LLM call + per-lookup spans
├─ route_after_eligibility (router)            built-in, records the branch
├─ eligibility, risk_scoring, recommendation, escalate_to_human (as above)
```

**Implementation.**

- `tracing/setup.py`: one function, used by the CLI and the tests, registers the global TracerProvider with our exporter, then builds the langsmith client in OTel-only mode. The CLI flushes the client and provider before exit (export is batched on a background thread).
- `@traceable` is applied only in `graph/nodes.py`, `reliability/retry.py` and `adapters/litellm_client.py`; `agents/` and `domain/` never import `langsmith`. Token usage is reported as `usage_metadata` on the LLM span, which langsmith exports as OTel GenAI attributes (`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.request.model`); the exporter maps them to the course fields. Non-LLM steps log `tokens_used: 0`, `model: null`.
- `CourseFormatSpanExporter` writes `traces/<case_id>.jsonl` and prints a per-case summary table (step, agent, attempt, status, duration, tokens, cost, LiteLLM cost) for the screenshots.
- Tests: `conftest.py` installs a session-scoped provider with `SimpleSpanProcessor` + `InMemorySpanExporter` (once per xdist worker); a per-test fixture clears it and flushes langsmith; graph tests assert span structure.
- **PII redaction (stretch):** all fixture PII is synthetic. If built, one redaction callable is passed to the langsmith client as `hide_inputs` / `hide_outputs`, hashing (SHA-256, salted, first 12 hex chars) or masking name, DOB, address, license number and VIN, and a test asserts no raw fixture value appears in any exported record.

**Cost.** Computed from token counts and `config/pricing.yaml` (per-model input and output price per million tokens, with an as-of date). Claude on Foundry is billed through the Microsoft Marketplace at Anthropic's standard API pricing, so `pricing.yaml` cites that price list. Our `pricing.yaml` figure is the source of truth, because custom deployment names may not match LiteLLM's price map; LiteLLM's reported cost is recorded alongside as `litellm_cost_usd` (`null` when it cannot price the deployment) so its accuracy can be measured. Cross-checks: token totals in the traces are compared against the per-model token counts in the Foundry portal for the run window; the Azure Cost Management figure (one CCU line, grouped by the Foundry resource) is added only if subscription access allows, noting it lags about a day.

**Budgets, set before measuring** (Part 4 compares measured traces to these):

| Use case | Latency target | Cost target | Notes |
| --- | --- | --- | --- |
| Real-time quote flow (design target) | p95 under 15s end to end | aim under $0.05/case | applicant is waiting; enrichment runs in parallel to cut the critical path |
| Overnight batch | no latency limit | same per-case cost, batch APIs could lower it | throughput bound by Foundry rate limits |

**Part 4 method.** Run the 8 non-fault paths live (APP-0001 to 0006, 0008 and 0009) 3 times each, 24 runs in total. Report p50, p95 and max per agent and end to end, grouped by path (approve, deny, refer), plus tokens and cost per case, the critical path, the retry cost from APP-0008, and a three-way cost comparison (ours vs LiteLLM-reported vs Foundry portal). The real-time verdict is made at p95 against the 15s target, not at the mean; the batch verdict is made on cost per case and throughput.

## Testing strategy

All tests follow the aaa-unit-testing skill: one assert per test, `test_<unit>_<condition>_<expected>` names, visible Arrange-Act-Assert, fakes over mocks, `slow`/`eval` markers, strict xfail for known bugs. Every unit is written test-first: name the behaviour, watch it fail for the right reason, write the minimum code, refactor.

**Test layers.**

| Layer | What | Marker | Runs |
| --- | --- | --- | --- |
| Real twins (deliverable 2 lead) | one `test_real_` per agent against Foundry via LiteLLM with a hardcoded known input and loose, reasonable-output asserts (intake extracts the VIN, adjustment within ±0.05, rationale mentions each reason code), plus one full-pipeline run | slow + eval, skipped without key, `--reruns 1` | push to main, manual dispatch, non-blocking |
| Unit | pure rules (points, eligibility, discrepancy, scoring, tiers, decision precedence, refer triggers, checklist, cost), each agent with fakes, adapters with fake transports | none (fast) | every push, seconds |
| Data guards | fixture apps parse, each covers a distinct path, config weights sum to 1.0, points table matches schedule | none (fast) | every push |
| Graph | full pipeline end to end with fakes: 9 mock applications plus the undisclosed-DUI variant, decision + reason codes each as separate tests | none (fast) | every push |
| Invariants | no eligible person is ever denied, parametrized over every LLM fake; no LLM output can change the guard's outcome | none (fast) | every push |

Deliverable 2 shows the real twins first, then the fake-backed agent tests as a second layer, with a caption saying which is which.

**Fake catalogue** (`tests/fakes/`):

- `StubLLMClient`: canned parsed output per role.
- `SpyLLMClient`: records role, messages and schema for prompt-content asserts (for example, that the recommendation prompt contains the guard outcome).
- `ExplodingLLMClient`: proves the risk scoring LLM is never called for a denied applicant.
- `FaultInjectingLLMClient`: timeout always / once, per role and case id, raising immediately.
- `FakeMVR`, `FakeClaims`, `FakeVIN`: deterministic records keyed by license or VIN, with `not_found` and `ServiceError` modes.
- `FakeClock`, `FakeSleeper`: deterministic 36-month lookback, instant backoff, controllable wall budget.
- `InMemoryCaseRepository`, `InMemorySpanExporter`.

**Example names** (the collected list should read as the spec): `test_eligibility_seven_points_is_ineligible`, `test_eligibility_six_points_is_eligible`, `test_eligibility_dui_within_36_months_disqualifies`, `test_eligibility_violation_older_than_36_months_is_ignored`, `test_points_undisclosed_mvr_event_is_counted`, `test_points_event_in_both_sources_counted_once`, `test_discrepancy_mvr_event_without_disclosure_is_flagged`, `test_decision_undisclosed_dui_on_mvr_denies`, `test_decision_undisclosed_dui_on_mvr_keeps_discrepancy_code`, `test_tier_score_clamps_adjustment_above_bound`, `test_risk_scoring_out_of_bounds_after_repair_sets_clamped_flag`, `test_decision_deny_has_no_tier`, `test_checklist_material_discrepancy_names_the_event`, `test_intake_missing_vin_returns_null_not_guess`, `test_with_retry_timeout_twice_then_success_returns_result`, `test_with_retry_budget_exhausted_keeps_last_error`, `test_enrichment_claims_exhausted_continues_with_claims_unavailable`, `test_pipeline_risk_timeout_always_refers_with_escalation_code`.

**Mock application catalog** (`fixtures/applications/*.json`, one end-to-end test each):

| ID | Scenario | Expected |
| --- | --- | --- |
| APP-0001 | 10 yrs licensed, clean, sedan, 9k mi | approve, preferred |
| APP-0002 | DUI 18 months ago | deny (disqualifier), NJ PAIP note; risk scoring skipped, tier and risk score `None` |
| APP-0003 | 1 at-fault accident + minor speeding (7 pts) | deny, ineligible; risk scoring skipped, recommendation explains |
| APP-0004 | clean disclosure, MVR shows undisclosed speeding | refer, MATERIAL\_DISCREPANCY |
| APP-0005 | eligible primary, second driver 7+ pts | refer, HOUSEHOLD\_DRIVER\_INELIGIBLE |
| APP-0006 | 2 yrs licensed, 18k mi, sports car under $80k, 4 pts | approve, nonstandard |
| APP-0007 | APP-0001 with risk scoring timing out every attempt | refer, ESCALATED\_RISK\_SCORING\_TIMEOUT |
| APP-0008 | APP-0001 with risk scoring timing out once | approve, preferred; trace shows attempt 2 |
| APP-0009 | missing VIN | refer at intake, MISSING\_REQUIRED\_FIELD |

The undisclosed-DUI case is not a separate fixture: a decision-policy unit test plus one graph test that reuses APP-0004 with the MVR fake swapped to show a DUI 12 months ago (expected: deny, with both `DISQUALIFIER_DUI` and `MATERIAL_DISCREPANCY`).

Traces for APP-0001, 0003 and 0005 are the three required in deliverable 5; APP-0007 and 0008 are the Part 5 screenshots. Gates: pytest-randomly order, pytest-xdist parallel, `pytest.approx` for every score; coverage on `src/` is reported (85% gate is stretch, live adapter excluded).

## Repo, tooling and CI

The repo is organized by ports and adapters: domain logic and agents depend only on interfaces in `ports/`, and everything that touches the outside world lives in `adapters/`.

```text
nj-auto-underwriting/
  pyproject.toml  uv.lock  .pre-commit-config.yaml  .env.example
  config/        nj_points.yaml  tier_weights.yaml  pricing.yaml  llm_routes.yaml  vehicles.yaml  territories.yaml
  prompts/       intake_v1.md  enrichment_v1.md  risk_v1.md  recommendation_v1.md
  fixtures/      applications/APP-0001..0009.json  mvr/  claims/  vin/
  src/underwriting/
    domain/      models.py  points.py  discrepancy.py  eligibility.py  scoring.py  decision_policy.py  checklist.py  reason_codes.py
    ports/       llm.py  enrichment.py  repository.py  clock.py
    agents/      intake.py  enrichment.py  risk_scoring.py  recommendation.py
    adapters/    litellm_client.py  fault_injection.py  fixture_enrichment.py  sqlite_repository.py
    reliability/ retry.py  errors.py
    tracing/     setup.py  exporter.py  redaction.py  cost.py
    graph/       state.py  nodes.py  build.py
    settings.py  cli.py
  tests/  fakes/  unit/  graph/  real/  conftest.py
  traces/  docs/design.md  docs/cost_latency.md
  .github/workflows/ci.yml
```

**Tooling.** Python 3.12, uv (lockfile committed), ruff (lint + format), pyright in basic mode (strict is stretch), pytest with pytest-cov, pytest-randomly, pytest-xdist, pytest-rerunfailures, `--strict-markers`. pre-commit runs ruff, pyright and the fast suite. Settings via pydantic-settings from env; `.env` is gitignored and only `.env.example` is committed. CLI: `uv run underwrite run fixtures/applications/APP-0001.json` and `uv run underwrite demo` (all nine).

**CI** (`.github/workflows/ci.yml`, private GitHub repo):

1. **quality** (every push and PR): `uv sync --frozen` → `ruff check` → `ruff format --check` → `pyright`.
2. **fast-tests** (every push and PR, needs quality): `pytest -m "not slow" -n auto --cov=src`, then `underwrite demo` with fakes; uploads `traces/` as an artifact. This run is deliverable 8.
3. **slow-tests** (separate job, push to main and workflow\_dispatch, `continue-on-error: true`): `pytest -m slow -rs --reruns 1` with `AZURE_AI_API_KEY` and `AZURE_AI_API_BASE` from repo secrets; skips cleanly when absent. A green run is extra evidence, never a merge blocker.

## Implementation plan

The work is 33 tickets in 8 epics, ordered by dependency rather than date, so each maps to one Linear issue with its blocked-by relations. The dependencies encode the lab's suggested approach: standalone agents first, two agents connected before the rest, tracing before more nodes, failure handling last. Every ticket is test-first: name the behaviours, watch them fail for the right reason, write the minimum code, refactor. "Done when" is each ticket's acceptance criteria. Tickets or parts marked **(stretch)** are built only after UW-29 is green; the stretch order is listed at the end.

### Epic 1: Foundation

- **UW-01 Repo scaffold and toolchain.** Blocked by: none. Done when: uv project, ruff, pyright (basic), pytest with registered `slow`/`eval` markers, `--strict-markers` and pytest-rerunfailures, pre-commit hooks, `.env.example`; `uv run pytest` passes on an empty suite.
- **UW-02 CI quality and fast-tests jobs.** Blocked by: UW-01. Done when: `ci.yml` runs ruff, pyright and `pytest -m "not slow"` with coverage reported; first green run on the private repo.
- **UW-03 Design doc committed.** Blocked by: UW-01. Done when: `docs/design.md` holds the revised Part 1 decision and contracts (repository as the shared store, three reasons, `Status` enum), committed before any `agents/` code (deliverable 1).

### Epic 2: Domain core (pure code, no LLM)

- **UW-04 Domain models and reason codes.** Blocked by: UW-01. Done when: Pydantic models for applicant, drivers, vehicle, disclosures, enrichment results, eligibility, risk (with `adjustment_clamped`), decision (`tier` and `risk_score` optional); `Status` enum; `ReasonCode` enum including `CLAIMS_UNAVAILABLE` and `BUDGET_EXCEEDED`; validation tests per required field.
- **UW-05 Points calculator.** Blocked by: UW-04. Done when: `nj_points.yaml` loaded; points computed from the deduplicated union of MVR and disclosed events; one parametrized test per schedule row; 36-month boundary tests (day before, day of, day after); dedup and undisclosed-event tests.
- **UW-06 Eligibility rules.** Blocked by: UW-05. Done when: 6 points eligible, 7 ineligible, each hard disqualifier, household rule, per-driver eligible flag, no borderline exception.
- **UW-07 Tier scoring.** Blocked by: UW-04. Done when: each normalizer at its band edges, weights sum to 1.0, record weight > experience > mileage, final score clamped to \[0, 1\], adjustment schema bound to ±0.05, clamp-and-flag helper, tier cutoffs.
- **UW-08 Discrepancy, decision policy, refer triggers and checklist.** Blocked by: UW-06, UW-07. Done when: deterministic discrepancy set difference; precedence rules in order with all applicable reason codes kept; undisclosed-DUI-on-MVR denies with both codes; each refer trigger tested alone; deny leaves tier and risk score `None`; one checklist item template per reason code, each tested; invariant test that no eligible person is ever denied, parametrized over outcomes including a forced deny.

### Epic 3: Ports, fakes and reliability

- **UW-09 Port interfaces.** Blocked by: UW-04. Done when: `LLMClient`, `MVRService`, `ClaimsService`, `VINService`, `CaseRepository`, `Clock` protocols with typed results (`LLMResult`, `NotFound`, `ServiceError`).
- **UW-10 Test fakes catalogue.** Blocked by: UW-09. Done when: stub, spy and exploding LLM clients, fixture enrichment fakes with not\_found and error modes, fake clock and sleeper, in-memory repository; each fake has a sanity test.
- **UW-11 Retry helper.** Blocked by: UW-10. Done when: `with_retry` retries only retryable errors, max 3 attempts, one schema-repair attempt, backoff sequence verified with the fake sleeper, 60s case budget checked before each attempt, budget exhaustion keeps the last error with `BUDGET_EXCEEDED` secondary, `AgentFailed` carries agent, error type, attempts, last error, budget flag; each attempt is its own `@traceable` span (3 spans when exhausted, 2 when recovered on the second).
- **UW-12 Fault-injection wrappers.** Blocked by: UW-10. Done when: `FaultInjectingLLMClient` and enrichment equivalent honour `FAULT_INJECTION` (role, error, case id, always or once) and raise immediately without sleeping.

### Epic 4: Adapters

- **UW-13 LiteLLM client and Router.** Blocked by: UW-09. Done when: `llm_routes.yaml` (extraction = Haiku, reasoning = Sonnet, no reasoning fallback, `num_retries: 0`); `response_format` structured output re-validated; usage mapped to `LLMResult`; each call in a `@traceable(run_type="llm")` span with usage and `prompt_version`; LiteLLM's reported cost kept as `litellm_cost_usd`; LiteLLM OTel callback off; fast tests with a fake transport; LiteLLM types never leave the adapter. Extraction fallback model is **(stretch)**.
- **UW-14 Fixture enrichment adapters and application fixtures.** Blocked by: UW-09. Done when: MVR, claims and VIN JSON fixtures with simulated latency; APP-0001 to APP-0009 inputs (APP-0006 vehicle under $80k); data-guard tests (every app parses, each covers a distinct path).
- **UW-15 SQLite case repository.** Blocked by: UW-09. Done when: `cases` (upserted per node), `referral_queue`, `decisions_audit` tables; round-trip tests against a temp database; same contract tests pass for the in-memory repository.

### Epic 5: Standalone agents (Part 2)

- **UW-16 Intake agent.** Blocked by: UW-10, UW-11. Done when: `prompts/intake_v1.md`; normalization cases (dates, VIN, mileage, license); missing values return null, never a guess; missing required field produces `MISSING_REQUIRED_FIELD`.
- **UW-17 Enrichment agent.** Blocked by: UW-08, UW-10, UW-11, UW-14. Done when: three lookups run in parallel on a `ContextThreadPoolExecutor` and retry independently; not\_found semantics per source; exhausted claims yields `CLAIMS_UNAVAILABLE` and continues; exhausted MVR or VIN raises `AgentFailed`; Haiku maps descriptions to canonical event types; discrepancy comes from the domain function, so an undisclosed violation or accident yields `MATERIAL_DISCREPANCY` deterministically.
- **UW-18 Risk scoring agent.** Blocked by: UW-07, UW-10, UW-11. Done when: base score passed through unchanged by code; bounded LLM adjustment applied with its cited factor; out-of-bounds output gets one repair, then is clamped with `adjustment_clamped` and the confidence deduction.
- **UW-19 Recommendation agent.** Blocked by: UW-08, UW-10, UW-11. Done when: prompt receives the guard outcome (spy asserts it) and the rationale explains it; runs on deny with no risk input; code-built checklist attached on refer with an optional Sonnet summary; no LLM output changes the outcome.
- **UW-20 Real-model twins.** Blocked by: UW-13, UW-16, UW-17, UW-18, UW-19. Done when: one `test_real_` per agent marked `slow` + `eval`, hardcoded known input, loose reasonable-output asserts, skipped without keys, passing against Foundry (deliverable 2 lead).

### Epic 6: Tracing

- **UW-21 LangSmith OTel-only tracing and course-format exporter.** Blocked by: UW-01. Done when: `langsmith[otel]` in OTel-only mode with our global provider registered first (no key, no network); span tree graph → node → agent → attempt → LLM, router spans record branches; agent span input = state slice read and output = typed result; tokens and cost summed across attempts; no synthetic skipped span, summary table notes "not run (deny)"; `CourseFormatSpanExporter` writes JSONL and prints a summary table; shared setup with flush on CLI exit; session-scoped `InMemorySpanExporter` fixture in tests; `agents/` and `domain/` never import `langsmith`.
- **UW-22 PII redaction (stretch).** Blocked by: UW-21. Done when: one redaction callable passed to the langsmith client as `hide_inputs` / `hide_outputs` hashes or masks name, DOB, address, license and VIN; test asserts no raw fixture value appears in exported records.
- **UW-23 Cost calculation.** Blocked by: UW-21. Done when: `pricing.yaml` with as-of date citing Anthropic's standard API pricing; per-span and per-case cost computed from tokens, including failed attempts, as the source of truth; LiteLLM's `litellm_cost_usd` kept alongside and the per-case summary shows both totals and their difference; tests with known token counts.

### Epic 7: Pipeline graph (Part 3)

- **UW-24 State and first two nodes.** Blocked by: UW-15, UW-16, UW-17, UW-21. Done when: `graph/state.py`, node adapters that upsert the case row, intake to enrichment connected, agent calls wrapped in `@traceable` agent spans; graph test passes and asserts the span structure; a legible two-node trace is produced.
- **UW-25 Remaining nodes.** Blocked by: UW-24, UW-18, UW-19. Done when: eligibility, risk scoring and recommendation added one at a time, each with a graph test and a trace check; conditional edge skips risk scoring on deny, the router span records the branch, and a test asserts APP-0003 has no risk-scoring span.
- **UW-26 Escalation route.** Blocked by: UW-25. Done when: node adapters catch `AgentFailed` and set `status = needs_review`; conditional edges route to `escalate_to_human`; refer with `ESCALATED_*` code (plus `BUDGET_EXCEEDED` when applicable) and reviewer checklist written to `referral_queue`; no exception escapes the graph.
- **UW-27 CLI.** Blocked by: UW-26. Done when: `underwrite run <file>` and `underwrite demo` commands. Checkpointer resume of a failed case is **(stretch)**.
- **UW-28 End-to-end tests for all nine applications.** Blocked by: UW-26, UW-14. Done when: decision and reason code asserted as separate tests per application, plus the APP-0004 undisclosed-DUI variant and the `None` tier on APP-0002, with fakes, in the fast suite.

### Epic 8: Evidence and submission

- **UW-29 Failure demonstration (Part 5).** Blocked by: UW-26, UW-12. Done when: APP-0007 (timeout always) refers with `ESCALATED_RISK_SCORING_TIMEOUT`, trace showing attempt spans 1 ✗, 2 ✗, 3 ✗ then `escalate_to_human`; APP-0008 (timeout once) recovers, trace showing attempt spans 1 ✗, 2 ✓; terminal output and traces saved (deliverable 7).
- **UW-30 Live traces.** Blocked by: UW-27, UW-13, UW-23. Done when: APP-0001, 0003 and 0005 run against Foundry; JSONL and summary tables saved (deliverable 5).
- **UW-31 Slow-tests CI job.** Blocked by: UW-02, UW-20. Done when: separate non-blocking job runs on push to main and manual dispatch with repo secrets and `--reruns 1`; skips cleanly without them; a green run captured as extra evidence.
- **UW-32 Cost and latency analysis (Part 4).** Blocked by: UW-30. Done when: 24 live runs (8 non-fault paths × 3); `docs/cost_latency.md` with per-agent and end-to-end latency (p50, p95, max) grouped by path, tokens and cost per case, retry cost from APP-0008, critical path, token totals cross-checked against the Foundry portal (Cost Management figure if accessible), three-way cost comparison (ours vs LiteLLM-reported vs portal), and a real-time verdict at p95 vs batch verdict against the budgets (deliverable 6).
- **UW-33 Submission PDF.** Blocked by: UW-03, UW-20, UW-29, UW-30, UW-31, UW-32. Done when: test names reviewed as a spec, deliverable 2 captioned (real twins first, fake-backed second), screenshots assembled in deliverable order into one PDF.

### Stretch order (after UW-29 is green)

1. UW-22 PII redaction.
2. Extraction fallback model (UW-13).
3. pyright strict.
4. Checkpointer resume (UW-27).
5. 85% coverage gate in CI.

## Deliverables and rubric map

Every rubric line has a named artifact, and the PDF follows the deliverable order.

| # | Deliverable | Evidence (screenshot of) | Rubric line | Points |
| --- | --- | --- | --- | --- |
| 1 | State/memory decision | `docs/design.md` Part 1 section, commit dated before agent code | designed and justified before implementation | 8 |
| 2 | Agent unit tests passing | `test_real_` output per agent first, then each agent's fake-backed test file + `pytest tests/unit/agents -v` | four agents implemented and unit tested | 15 |
| 3 | Pipeline code | `graph/state.py`, `graph/nodes.py`, `graph/build.py`, `SqliteCaseRepository` upsert | pipeline connects all four via chosen pattern | 15 |
| 4 | Tracing implementation | `tracing/setup.py` (langsmith OTel-only config), `tracing/exporter.py`, `@traceable` wrapping in nodes / retry / LiteLLM adapter, attempt aggregation, span-tree tests | agent, input/output, duration, tokens per step | 15 |
| 5 | Three full traces | summary tables + JSONL for APP-0001, 0003, 0005 (live) | traces captured and legible | 8 |
| 6 | Cost/latency analysis | `docs/cost_latency.md` with table and verdict | accurate, specific, justified conclusion | 12 |
| 7 | Simulated failure | fault config, `retry.py`, escalation node, terminal output for APP-0007 and 0008 | retry then escalate, no crash, no silent wrong answer | 17 |
| 8 | Passing pipeline | green GitHub Actions fast-tests run | submitted and passing | 10 |

**Future work** (documented, not built): checkpointer-based resume of failed cases (if not reached as stretch); LiteLLM Proxy as a gateway with virtual keys and budgets; human-in-the-loop review via LangGraph interrupts on referred cases; circuit breaker per provider; queue or webhook intake front end; a trace UI (LangSmith hybrid mode, Phoenix or Jaeger) for visualization; Entra ID instead of API keys; Postgres repository adapter; real NJ points schedule and filed underwriting rules.
