"""Intake agent: Haiku normalizes the raw form; code decides what counts as missing.

The LLM is a stub here, so these tests pin what the agent's own code guarantees: what it sends,
how it checks and canonicalizes what comes back, and that a value the applicant never gave is
reported missing even when the model invents one.
"""

import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from tests.fakes.llm import SpyLLMClient, StubLLMClient
from underwriting.adapters.fault_injection import FaultInjectingLLMClient, FaultPlan, parse_faults
from underwriting.agents.intake import (
    INTAKE_TIMEOUT_S,
    PROMPT_FILE,
    PROMPT_VERSION,
    ExtractedDriver,
    IntakeExtraction,
    IntakeResult,
    intake_agent,
)
from underwriting.domain.models import (
    Applicant,
    DisclosedEvent,
    Ownership,
    PrimaryUse,
    RawApplication,
)
from underwriting.domain.reason_codes import Agent, ReasonCode
from underwriting.ports.llm import LLMClient
from underwriting.reliability.retry import Attempt

ROOT = Path(__file__).parents[3]
APPLICATIONS = ROOT / "fixtures" / "applications"
AGENTS_DIR = ROOT / "src" / "underwriting" / "agents"


def _raw(case_id: str, **changes: Any) -> RawApplication:
    raw = RawApplication.model_validate_json((APPLICATIONS / f"{case_id}.json").read_text())
    return raw.model_copy(update=changes)


APP_0001 = _raw("APP-0001")

# What a well-behaved Haiku returns for APP-0001.
WHITFIELD = ExtractedDriver(
    full_name="Dana Whitfield",
    date_of_birth=date(1984, 3, 14),
    license_number="W3157 42086 19734",
    year_first_licensed=2016,
    disclosures=[],
)
EXTRACTION = IntakeExtraction(
    drivers=[WHITFIELD],
    street="14 Alexander St",
    city="Princeton",
    state="NJ",
    garaging_zip="08540",
    vin="1HGCV1F34MA012345",
    annual_mileage=9000,
    primary_use=PrimaryUse.COMMUTE,
    ownership=Ownership.FINANCED,
    anti_theft_devices=["Factory alarm"],
    phone="609-555-0141",
    email="dana.whitfield@example.com",
)


def _extraction(**changes: Any) -> IntakeExtraction:
    return EXTRACTION.model_copy(update=changes)


def _with_driver(**changes: Any) -> IntakeExtraction:
    return _extraction(drivers=[WHITFIELD.model_copy(update=changes)])


def _run(
    raw: RawApplication = APP_0001,
    extraction: IntakeExtraction = EXTRACTION,
    *,
    attempt: Attempt | None = None,
) -> IntakeResult:
    return intake_agent(raw, StubLLMClient({"extraction": extraction}), attempt=attempt)


def _applicant(result: IntakeResult) -> Applicant:
    if result.applicant is None:
        raise AssertionError(f"no applicant; missing {result.missing_fields}")
    return result.applicant


def _spy_run(attempt: Attempt | None = None) -> SpyLLMClient:
    spy = SpyLLMClient({"extraction": EXTRACTION})
    intake_agent(APP_0001, spy, attempt=attempt)
    return spy


class _Answer(BaseModel):
    value: int


def _validation_error() -> ValidationError:
    try:
        _Answer.model_validate({"value": "nine thousand"})
    except ValidationError as error:
        return error
    raise AssertionError("the model accepted invalid input")


# ---------- the LLM call ----------
def test_intake_asks_the_extraction_role():
    assert _spy_run().calls[0].role == "extraction"


def test_intake_asks_for_the_extraction_schema():
    assert _spy_run().calls[0].schema is IntakeExtraction


def test_intake_uses_the_five_second_timeout():
    assert _spy_run().calls[0].timeout_s == pytest.approx(INTAKE_TIMEOUT_S)


def test_intake_timeout_is_five_seconds():
    assert pytest.approx(5.0) == INTAKE_TIMEOUT_S


def test_intake_labels_the_call_with_its_prompt_version():
    assert _spy_run().calls[0].prompt_version == "intake_v1"


def test_intake_prompt_version_names_the_prompt_file():
    assert PROMPT_FILE.name == f"{PROMPT_VERSION}.md"


def test_intake_system_message_is_the_prompt_file():
    assert _spy_run().calls[0].messages[0].content == PROMPT_FILE.read_text().strip()


def test_intake_sends_the_form_as_typed():
    assert "9,000 miles" in _spy_run().calls[0].prompt_text


def test_intake_sends_the_application_date():
    assert "2026-11-15" in _spy_run().calls[0].prompt_text


def test_intake_first_attempt_sends_no_repair_note():
    assert "failed validation" not in _spy_run().calls[0].prompt_text


def test_intake_repair_attempt_tells_the_model_what_failed():
    spy = _spy_run(Attempt(number=2, repair_of=_validation_error()))

    assert "failed validation" in spy.calls[0].prompt_text


def test_intake_llm_failure_propagates_for_the_retry_layer():
    client = FaultInjectingLLMClient(
        StubLLMClient({"extraction": EXTRACTION}),
        FaultPlan(parse_faults("intake:timeout:APP-0001:always")),
        agent=Agent.INTAKE,
        case_id="APP-0001",
    )

    with pytest.raises(TimeoutError):
        intake_agent(APP_0001, client)


# ---------- the prompt ----------
def test_intake_prompt_tells_the_model_never_to_guess():
    assert "never guess" in PROMPT_FILE.read_text().lower()


def test_intake_prompt_asks_for_null_when_a_value_is_missing():
    assert "null" in PROMPT_FILE.read_text()


# ---------- complete application ----------
def test_intake_complete_application_builds_the_applicant():
    assert _applicant(_run()).vehicle.vin == "1HGCV1F34MA012345"


def test_intake_complete_application_has_no_missing_fields():
    assert _run().missing_fields == []


def test_intake_complete_application_has_no_reason_codes():
    assert _run().reason_codes == []


def test_intake_keeps_the_normalized_mileage():
    assert _applicant(_run()).vehicle.annual_mileage == 9000


def test_intake_keeps_the_normalized_date_of_birth():
    assert _applicant(_run()).drivers[0].date_of_birth == date(1984, 3, 14)


def test_intake_keeps_normalized_disclosures():
    disclosure = DisclosedEvent(event_date=date(2025, 6, 14), description="Speeding ticket")
    result = _run(extraction=_with_driver(disclosures=[disclosure]))

    assert _applicant(result).drivers[0].disclosures == [disclosure]


# ---------- canonicalization in code ----------
def test_intake_canonicalizes_a_lowercase_spaced_vin():
    result = _run(extraction=_extraction(vin=" 1hgcv1f34ma 012345 "))

    assert _applicant(result).vehicle.vin == "1HGCV1F34MA012345"


@pytest.mark.parametrize(
    "vin",
    [
        pytest.param("1HGCV1F34MA01234", id="16-characters"),
        pytest.param("1HGCV1F34MA0123456", id="18-characters"),
        pytest.param("1HGCV1F34MO012345", id="letter-O"),
    ],
)
def test_intake_invalid_vin_is_reported_missing(vin: str):
    assert _run(extraction=_extraction(vin=vin)).missing_fields == ["vehicle.vin"]


def test_intake_formats_an_unspaced_nj_license_number():
    result = _run(extraction=_with_driver(license_number="w31574208619734"))

    assert _applicant(result).drivers[0].license_number == ("W3157 42086 19734")


def test_intake_invalid_license_number_is_reported_missing():
    result = _run(extraction=_with_driver(license_number="W3157 42086"))

    assert result.missing_fields == ["drivers[0].license_number"]


def test_intake_trims_a_zip_plus_four_to_five_digits():
    result = _run(extraction=_extraction(garaging_zip="08540-1234"))

    assert _applicant(result).address.garaging_zip == "08540"


def test_intake_date_of_birth_after_the_application_is_reported_missing():
    result = _run(extraction=_with_driver(date_of_birth=date(2027, 1, 1)))

    assert result.missing_fields == ["drivers[0].date_of_birth"]


def test_intake_first_licensed_after_the_application_is_reported_missing():
    result = _run(extraction=_with_driver(year_first_licensed=2030))

    assert result.missing_fields == ["drivers[0].year_first_licensed"]


# ---------- missing values: null, never a guess ----------
def test_intake_missing_vin_returns_null_not_guess():
    # The form has no VIN, but the model invents one: code must not keep it.
    result = _run(_raw("APP-0001", vin=None))

    assert result.extraction.vin is None


def test_intake_missing_vin_is_a_missing_required_field():
    assert _run(_raw("APP-0001", vin=None)).missing_fields == ["vehicle.vin"]


def test_intake_missing_required_field_produces_the_reason_code():
    assert _run(_raw("APP-0001", vin=None)).reason_codes == [ReasonCode.MISSING_REQUIRED_FIELD]


def test_intake_missing_required_field_leaves_no_applicant():
    assert _run(_raw("APP-0001", vin=None)).applicant is None


def test_intake_app_0009_reports_its_missing_vin():
    raw = _raw("APP-0009")
    extraction = _extraction(vin=None)

    assert _run(raw, extraction).missing_fields == ["vehicle.vin"]


def test_intake_blank_form_value_counts_as_missing():
    assert _run(_raw("APP-0001", vin="   ")).missing_fields == ["vehicle.vin"]


def test_intake_value_the_model_could_not_read_is_missing():
    assert _run(extraction=_extraction(annual_mileage=None)).missing_fields == [
        "vehicle.annual_mileage"
    ]


def test_intake_missing_optional_field_is_listed_separately():
    result = _run(_raw("APP-0001", phone=None))

    assert result.missing_optional_fields == ["phone"]


def test_intake_missing_optional_field_is_not_a_required_gap():
    assert _run(_raw("APP-0001", phone=None)).missing_fields == []


def test_intake_missing_optional_field_still_builds_the_applicant():
    assert _applicant(_run(_raw("APP-0001", phone=None))).phone is None


def test_intake_unanswered_disclosures_are_a_missing_required_field():
    driver = APP_0001.drivers[0].model_copy(update={"disclosures": None})

    assert _run(_raw("APP-0001", drivers=[driver])).missing_fields == ["drivers[0].disclosures"]


def test_intake_empty_disclosures_are_an_answer_not_a_gap():
    assert _run().missing_fields == []


def test_intake_second_driver_gap_names_the_driver():
    raw = _raw("APP-0005")
    grace, daniel = raw.drivers
    raw = raw.model_copy(
        update={"drivers": [grace, daniel.model_copy(update={"date_of_birth": None})]}
    )
    extraction = _extraction(drivers=[WHITFIELD, WHITFIELD])

    assert _run(raw, extraction).missing_fields == ["drivers[1].date_of_birth"]


def test_intake_driver_the_model_dropped_is_entirely_missing():
    raw = _raw("APP-0005")

    assert _run(raw, EXTRACTION).missing_fields == [
        "drivers[1].full_name",
        "drivers[1].date_of_birth",
        "drivers[1].license_number",
        "drivers[1].year_first_licensed",
        "drivers[1].disclosures",
    ]


# ---------- boundaries ----------
@pytest.mark.parametrize("path", sorted(AGENTS_DIR.glob("*.py")), ids=lambda path: path.name)
def test_agents_never_import_langgraph_or_langsmith(path: Path):
    imports = re.findall(r"^\s*(?:from|import)\s+(\w+)", path.read_text(), flags=re.MULTILINE)

    assert {"langgraph", "langsmith"}.isdisjoint(imports)


# ---------- real model (slow, paid) ----------
@pytest.mark.slow
@pytest.mark.eval
def test_real_intake_extracts_the_vin(real_llm: LLMClient):
    # APP-0001 with its VIN typed in lower case and padded, as an applicant might.
    result = intake_agent(_raw("APP-0001", vin="  1hgcv1f34ma012345 "), real_llm)

    assert _applicant(result).vehicle.vin == "1HGCV1F34MA012345"
