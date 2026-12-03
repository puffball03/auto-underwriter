"""Offline LLM: a deterministic, rule-based stand-in so the CLI demo runs without Foundry keys.

It answers the same messages the real agents send, so these tests drive it through the agents
and the agents' own message formats rather than through hand-built prompts.
"""

import json

import pytest
from pydantic import BaseModel

from tests.support.fixture_world import CANONICAL_EVENTS, raw
from underwriting.adapters.offline_llm import OFFLINE_MODEL, OfflineLLMClient
from underwriting.agents.enrichment import EventMapping
from underwriting.agents.intake import intake_agent
from underwriting.agents.recommendation import RationaleDraft
from underwriting.agents.risk_scoring import AdjustmentDraft
from underwriting.domain.models import EventType, PrimaryUse
from underwriting.ports.llm import LLMClient, Message


def _ask[T: BaseModel](schema: type[T], payload: dict[str, object]) -> T:
    messages = [
        Message(role="system", content="instructions"),
        Message(role="user", content=json.dumps(payload)),
    ]
    return (
        OfflineLLMClient()
        .complete(role="extraction", messages=messages, schema=schema, timeout_s=5.0)
        .parsed
    )


def _mapped(description: str) -> EventType:
    mapping = _ask(EventMapping, {"descriptions": [description]})
    return mapping.items[0].event_type


# ---------- shape ----------
def test_offline_llm_satisfies_protocol():
    client: LLMClient = OfflineLLMClient()

    assert isinstance(client, LLMClient)


def test_offline_llm_reports_its_model_name():
    result = OfflineLLMClient().complete(
        role="reasoning",
        messages=[Message(role="user", content="{}")],
        schema=AdjustmentDraft,
        timeout_s=8.0,
    )

    assert result.model == OFFLINE_MODEL


def test_offline_llm_unknown_schema_is_an_error():
    class _Unknown(BaseModel):
        value: int

    with pytest.raises(ValueError, match="_Unknown"):
        _ask(_Unknown, {})


# ---------- intake ----------
def test_offline_intake_builds_a_complete_applicant_for_app_0001():
    assert intake_agent(raw("APP-0001"), OfflineLLMClient()).missing_fields == []


def test_offline_intake_reads_the_mileage_as_a_number():
    result = intake_agent(raw("APP-0001"), OfflineLLMClient())

    assert result.extraction.annual_mileage == 9000


def test_offline_intake_maps_mixed_use_with_commuting_to_commute():
    result = intake_agent(raw("APP-0006"), OfflineLLMClient())

    assert result.extraction.primary_use is PrimaryUse.COMMUTE


def test_offline_intake_keeps_both_drivers_disclosures():
    result = intake_agent(raw("APP-0005"), OfflineLLMClient())

    assert [len(d.disclosures or []) for d in result.extraction.drivers] == [0, 2]


def test_offline_intake_leaves_a_missing_vin_missing():
    assert intake_agent(raw("APP-0009"), OfflineLLMClient()).missing_fields == ["vehicle.vin"]


# ---------- enrichment mapping ----------
@pytest.mark.parametrize(
    ("description", "event_type"),
    [pytest.param(text, event, id=text[:40]) for text, event in CANONICAL_EVENTS.items()],
)
def test_offline_mapping_agrees_with_the_canonical_table(description: str, event_type: EventType):
    assert _mapped(description) is event_type


def test_offline_mapping_maps_every_description_it_is_given():
    descriptions = list(CANONICAL_EVENTS)

    mapping = _ask(EventMapping, {"descriptions": descriptions})

    assert [item.description for item in mapping.items] == descriptions


@pytest.mark.parametrize(
    ("description", "event_type"),
    [
        pytest.param("Hail damage to roof and hood", EventType.COMPREHENSIVE_CLAIM, id="hail"),
        pytest.param("Struck while parked", EventType.NON_AT_FAULT_ACCIDENT, id="parked"),
        pytest.param("39:4-96 RECKLESS DRIVING", EventType.RECKLESS_DRIVING, id="reckless"),
        pytest.param("Failure to yield at a stop sign", EventType.FAILURE_TO_YIELD, id="yield"),
        pytest.param("Improper passing on the right", EventType.IMPROPER_PASSING, id="passing"),
    ],
)
def test_offline_mapping_covers_the_other_event_types(description: str, event_type: EventType):
    assert _mapped(description) is event_type


# ---------- risk scoring and recommendation ----------
def test_offline_risk_scoring_proposes_no_adjustment():
    assert _ask(AdjustmentDraft, {"base_score": 0.075}).adjustment == pytest.approx(0.0)


def test_offline_risk_scoring_cites_a_real_factor():
    assert _ask(AdjustmentDraft, {"base_score": 0.075}).factor == "points"


def test_offline_recommendation_explains_the_given_outcome():
    draft = _ask(RationaleDraft, {"outcome": "deny", "reason_codes": ["DISQUALIFIER_DUI"]})

    assert "DISQUALIFIER_DUI" in draft.rationale


def test_offline_recommendation_summarizes_only_a_refer():
    draft = _ask(RationaleDraft, {"outcome": "approve", "reason_codes": []})

    assert draft.reviewer_summary is None
