# State and memory design

Part 1 of the NJ auto underwriting pipeline. Decided Dec 2, 2026, before any agent code exists.

## Decision: a shared state store

The case record is **one row in the `cases` table of `SqliteCaseRepository`**, upserted by each node after its agent returns. **LangGraph's typed state is the runtime copy** of that record while a case runs through the graph. Agents never talk to each other directly. Each agent reads only its declared slice of the record and writes only its declared output.

```text
LangGraph state (runtime copy of the case record)

  intake ──► enrichment ──► eligibility ──┬──► risk scoring ──► recommendation ──► END
                              (code)      │                         ▲
                                          └──── deny: skip ─────────┘
    │            │              │                  │                  │
    ▼            ▼              ▼                  ▼                  ▼
SqliteCaseRepository: one `cases` row per case, upserted after every node
```

A node is a thin adapter: it selects the agent's input slice from state, calls the agent, writes the agent's output back to state and upserts the `cases` row. Agents are plain functions over typed inputs and outputs, so each one is unit-testable without LangGraph or a database.

## Why a shared store over message passing

1. **Auditability.** Underwriting decisions must be explainable after the fact. One record holds every intermediate result (the normalized application, the records found, the points, the score and the decision), so a reviewer or regulator reads one row instead of reassembling a message history.
2. **Partial results survive failure.** If risk scoring fails after its retries, intake and enrichment are already on the record, and the human reviewer starts from them. With message passing, the in-flight messages are lost with the failed step.
3. **Conditional routing.** The skip-on-deny edge and the escalation edge read flags (`eligibility.guard_outcome`, `errors`, `status`) from state. With message passing, every message would have to carry those flags through agents that do not use them.

**Not a reason, future work: resumability.** A persisted record makes it possible to resume a failed case without re-paying for completed LLM calls. This pipeline does not rely on it; it is listed as a stretch goal.

**Message passing, considered and rejected.** It gives looser coupling and makes each hand-off explicit, but this pipeline is a fixed, linear workflow with one gate and one escalation route, not a set of independent services. Its costs (lost partial results, flags threaded through every message, no single audit record) outweigh that benefit here.

## Agent read/write contract

The main risk of a shared store is an agent silently depending on, or overwriting, fields it does not own. Each agent's slice is fixed below and enforced by its function signature: an agent cannot see a field it is not passed.

| Step | Reads | Writes | LLM role |
| --- | --- | --- | --- |
| `intake_agent` | `raw_application` | `applicant` (drivers, address, vehicle, disclosures), `missing_fields` | Haiku normalizes raw string fields into the canonical schema; a missing required field is reported, never guessed |
| `enrichment_agent` | `applicant` | `enrichment` (MVR, claims and VIN results, `not_found` and `unavailable` sources), `discrepancies` | Haiku maps record and disclosure descriptions onto canonical event types and explains discrepancies; the discrepancy itself is computed in code |
| eligibility (code, not an agent) | `applicant`, `enrichment` | `eligibility` (points per driver, disqualifiers, eligible flags, guard outcome) | none |
| `risk_scoring_agent` (skipped on deny) | `applicant`, `enrichment`, `eligibility` | `risk` (base score, adjustment, `adjustment_clamped`, final score, tier, factors) | Sonnet explains the score and may adjust it by at most ±0.05 |
| `recommendation_agent` | `applicant`, `eligibility`, `risk` (if any), `discrepancies`, `errors` | `decision` (outcome, tier, risk score, reason codes, rationale, reviewer checklist) | Sonnet is given the guard's outcome and writes the rationale; it never proposes the outcome |
| every node | | appends to `errors` and `confidence_deductions`; sets `status` | |

Deterministic code decides anything legal or numeric. No model output can move a case across the eligibility line, and no model output chooses the outcome.

## The case record

Types live in `src/underwriting/domain/models.py`. All models are frozen: a node produces an updated copy, it never edits a record in place.

| Field | Type | Written by |
| --- | --- | --- |
| `case_id` | `str` | created with the case |
| `status` | `Status` | every node |
| `applicant` | `Applicant \| None` | intake |
| `missing_fields` | `list[str]` | intake |
| `enrichment` | `EnrichmentResult \| None` | enrichment |
| `discrepancies` | list of unmatched record events | enrichment |
| `eligibility` | `EligibilityResult \| None` | eligibility |
| `risk` | `Risk \| None` | risk scoring (stays `None` on a deny) |
| `decision` | `Decision \| None` | recommendation, or the escalation node |
| `errors` | list of structured agent failures | any node whose agent fails after retries |
| `confidence_deductions` | list of named deductions | any node |

## Status and outcome

A single `Status` enum tracks where the case is, and nothing else:

| Status | Meaning |
| --- | --- |
| `in_progress` | the case is moving through the graph (the starting value) |
| `needs_review` | an agent failed after its retries; set before the case is routed to escalation |
| `completed` | a decision exists and the case has left the graph |

**The outcome lives only in `decision.outcome`** (`approve`, `deny` or `refer`). There is no "referred" status, so the outcome is never stored twice and cannot disagree with itself.

**On a deny, `tier` and `risk_score` are `None`.** Risk scoring does not run for an ineligible applicant, so the schema makes both fields optional, and `Decision` rejects a deny that carries either one. An approve always carries a tier. A refer may have none, because an escalation can happen before risk scoring.

## Failure path through the store

When an agent exhausts its retries, its node appends the failure to `errors`, sets `status = needs_review` and upserts the row. The conditional edge routes the case to the escalation node, which writes a `refer` decision with an `ESCALATED_<AGENT>_<FAILURE_KIND>` reason code and a reviewer checklist listing the completed steps and the missing data, adds a row to the referral queue and sets `status = completed`. No exception leaves the graph, and every result produced before the failure is still on the record.
