"""Intake agent: Haiku normalizes the raw form; code decides what counts as missing.

The model only reformats what the applicant typed. Code then enforces the "never guess" rule:
a field that was absent or blank on the form is null in the result even if the model filled it,
and a value that fails the field's format check (VIN, NJ license, ZIP, dates) is reported
missing rather than repaired by guesswork.
"""

import json
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path

from pydantic import Field

from underwriting.domain.models import (
    Address,
    Applicant,
    DisclosedEvent,
    DomainModel,
    Ownership,
    PrimaryUse,
    RawApplication,
    RawDriver,
    Vehicle,
)
from underwriting.domain.reason_codes import ReasonCode
from underwriting.ports.llm import LLMClient, Message
from underwriting.reliability.retry import Attempt

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"
PROMPT_VERSION = "intake_v1"
PROMPT_FILE = PROMPTS_DIR / f"{PROMPT_VERSION}.md"
INTAKE_TIMEOUT_S = 5.0

_VIN = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")  # 17 characters; I, O and Q are never used
_NJ_LICENSE = re.compile(r"^[A-Z]\d{14}$")
_EARLIEST_LICENSE_YEAR = 1900


# ---------- the LLM's output schema ----------
class ExtractedDriver(DomainModel):
    full_name: str | None = None
    date_of_birth: date | None = None
    license_number: str | None = None
    year_first_licensed: int | None = None
    disclosures: list[DisclosedEvent] | None = None


class IntakeExtraction(DomainModel):
    """Every field nullable: null is the model's way to say the form did not give it."""

    drivers: list[ExtractedDriver] = Field(default_factory=list)
    street: str | None = None
    city: str | None = None
    state: str | None = None
    garaging_zip: str | None = None
    vin: str | None = None
    annual_mileage: int | None = Field(default=None, ge=0)
    primary_use: PrimaryUse | None = None
    ownership: Ownership | None = None
    anti_theft_devices: list[str] | None = None
    phone: str | None = None
    email: str | None = None


class IntakeResult(DomainModel):
    extraction: IntakeExtraction  # checked output, kept for the reviewer even when incomplete
    applicant: Applicant | None  # None when any required field is missing
    missing_fields: list[str] = Field(default_factory=list)  # required, e.g. "vehicle.vin"
    missing_optional_fields: list[str] = Field(default_factory=list)  # lower confidence only
    reason_codes: list[ReasonCode] = Field(default_factory=list)


# ---------- canonicalizers: return the canonical value, or None if it fails the check ----------
def _text(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    return value.strip()


def _vin(value: str | None) -> str | None:
    if value is None:
        return None
    vin = re.sub(r"[\s-]", "", value).upper()
    return vin if _VIN.match(vin) else None


def _nj_license(value: str | None) -> str | None:
    if value is None:
        return None
    compact = re.sub(r"[^A-Za-z0-9]", "", value).upper()
    if not _NJ_LICENSE.match(compact):
        return None
    return f"{compact[:5]} {compact[5:10]} {compact[10:]}"


def _zip(value: str | None) -> str | None:
    if value is None:
        return None
    digits = re.sub(r"\D", "", value)
    return digits[:5] if len(digits) in (5, 9) else None


def _given(raw: object) -> bool:
    """Whether the applicant actually answered: not null and, for text, not blank."""
    if raw is None:
        return False
    return not isinstance(raw, str) or bool(raw.strip())


class _Checker:
    """Collects checked values and the paths of fields that are missing."""

    def __init__(self) -> None:
        self.missing: list[str] = []
        self.missing_optional: list[str] = []

    def check[V](
        self,
        path: str,
        raw: object,
        extracted: V | None,
        canonical: Callable[[V | None], V | None] = lambda value: value,
        *,
        required: bool = True,
    ) -> V | None:
        value = canonical(extracted) if _given(raw) else None  # never keep an invented value
        if value is None:
            (self.missing if required else self.missing_optional).append(path)
        return value


def _check_driver(
    checker: _Checker, index: int, raw: RawDriver, extracted: ExtractedDriver, application: date
) -> ExtractedDriver:
    prefix = f"drivers[{index}]"

    def before_application(value: date | None) -> date | None:
        return value if value is not None and value < application else None

    def plausible_year(value: int | None) -> int | None:
        if value is None or not _EARLIEST_LICENSE_YEAR <= value <= application.year:
            return None
        return value

    return ExtractedDriver(
        full_name=checker.check(f"{prefix}.full_name", raw.full_name, extracted.full_name, _text),
        date_of_birth=checker.check(
            f"{prefix}.date_of_birth",
            raw.date_of_birth,
            extracted.date_of_birth,
            before_application,
        ),
        license_number=checker.check(
            f"{prefix}.license_number", raw.license_number, extracted.license_number, _nj_license
        ),
        year_first_licensed=checker.check(
            f"{prefix}.year_first_licensed",
            raw.first_licensed,
            extracted.year_first_licensed,
            plausible_year,
        ),
        disclosures=checker.check(f"{prefix}.disclosures", raw.disclosures, extracted.disclosures),
    )


def _check(raw: RawApplication, extracted: IntakeExtraction) -> tuple[IntakeExtraction, _Checker]:
    checker = _Checker()
    drivers = [
        _check_driver(
            checker,
            index,
            raw_driver,
            # Matched by position; a driver the model dropped is checked as entirely blank.
            extracted.drivers[index] if index < len(extracted.drivers) else ExtractedDriver(),
            raw.application_date,
        )
        for index, raw_driver in enumerate(raw.drivers)
    ]
    checked = IntakeExtraction(
        drivers=drivers,
        street=checker.check("address.street", raw.street, extracted.street, _text),
        city=checker.check("address.city", raw.city, extracted.city, _text),
        state=checker.check("address.state", raw.state, extracted.state, _text),
        garaging_zip=checker.check("address.garaging_zip", raw.zip, extracted.garaging_zip, _zip),
        vin=checker.check("vehicle.vin", raw.vin, extracted.vin, _vin),
        annual_mileage=checker.check(
            "vehicle.annual_mileage", raw.annual_mileage, extracted.annual_mileage
        ),
        primary_use=checker.check("vehicle.primary_use", raw.primary_use, extracted.primary_use),
        ownership=checker.check("ownership", raw.ownership, extracted.ownership, required=False),
        anti_theft_devices=checker.check(
            "anti_theft_devices",
            raw.anti_theft_devices,
            extracted.anti_theft_devices,
            required=False,
        ),
        phone=checker.check("phone", raw.phone, extracted.phone, _text, required=False),
        email=checker.check("email", raw.email, extracted.email, _text, required=False),
    )
    return checked, checker


def _applicant(checked: IntakeExtraction) -> Applicant:
    """Build the canonical applicant; only called once every required field is present."""
    return Applicant.model_validate(
        {
            "drivers": [driver.model_dump() for driver in checked.drivers],
            "address": Address.model_validate(
                {
                    "street": checked.street,
                    "city": checked.city,
                    "state": checked.state,
                    "garaging_zip": checked.garaging_zip,
                }
            ),
            "vehicle": Vehicle.model_validate(
                {
                    "vin": checked.vin,
                    "annual_mileage": checked.annual_mileage,
                    "primary_use": checked.primary_use,
                    "ownership": checked.ownership,
                    "anti_theft_devices": checked.anti_theft_devices,
                }
            ),
            "phone": checked.phone,
            "email": checked.email,
        }
    )


def _messages(raw: RawApplication, attempt: Attempt | None) -> list[Message]:
    form = raw.model_dump(mode="json", exclude={"case_id", "application_date"})
    payload = json.dumps(
        {"application_date": raw.application_date.isoformat(), "form": form}, indent=2
    )
    messages = [
        Message(role="system", content=PROMPT_FILE.read_text().strip()),
        Message(role="user", content=payload),
    ]
    if attempt is not None and attempt.repair_of is not None:
        messages.append(
            Message(
                role="user",
                content=(
                    f"Your previous answer failed validation:\n{attempt.repair_of}\n"
                    "Return JSON that matches the schema exactly."
                ),
            )
        )
    return messages


def intake_agent(
    raw: RawApplication, llm: LLMClient, *, attempt: Attempt | None = None
) -> IntakeResult:
    """Normalize ``raw`` with the extraction model and report every missing field.

    LLM errors propagate unchanged, so ``with_retry`` can retry or escalate them.
    """
    extracted = llm.complete(
        role="extraction",
        messages=_messages(raw, attempt),
        schema=IntakeExtraction,
        timeout_s=INTAKE_TIMEOUT_S,
        prompt_version=PROMPT_VERSION,
    ).parsed
    checked, checker = _check(raw, extracted)
    missing = checker.missing
    return IntakeResult(
        extraction=checked,
        applicant=None if missing else _applicant(checked),
        missing_fields=missing,
        missing_optional_fields=checker.missing_optional,
        reason_codes=[ReasonCode.MISSING_REQUIRED_FIELD] if missing else [],
    )
