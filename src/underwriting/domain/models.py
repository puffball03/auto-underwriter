"""Typed case record: the shared state every agent reads a slice of and writes its output to.

Models are frozen; nodes produce updated copies (``model_copy(update=...)``) instead of mutating.
"""

from datetime import date
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from underwriting.domain.reason_codes import Agent, FailureKind, ReasonCode

ADJUSTMENT_BOUND = 0.05

# Blank strings count as missing: the intake LLM may return "" instead of null.
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Zip = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^\d{5}$")]
Score = Annotated[float, Field(ge=0.0, le=1.0)]


class DomainModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------- enums ----------
class Status(StrEnum):
    IN_PROGRESS = "in_progress"
    NEEDS_REVIEW = "needs_review"
    COMPLETED = "completed"


class Outcome(StrEnum):
    APPROVE = "approve"
    DENY = "deny"
    REFER = "refer"


class GuardOutcome(StrEnum):
    """What the eligibility gate allows; the decision policy picks the final outcome."""

    ELIGIBLE = "eligible"  # approve or refer; never deny
    REFER = "refer"  # applicant eligible, another listed driver is not
    DENY = "deny"  # applicant ineligible


class Tier(StrEnum):
    PREFERRED = "preferred"
    STANDARD = "standard"
    NONSTANDARD = "nonstandard"


class PrimaryUse(StrEnum):
    COMMUTE = "commute"
    PLEASURE = "pleasure"
    BUSINESS = "business"


class Ownership(StrEnum):
    OWNED = "owned"
    FINANCED = "financed"
    LEASED = "leased"


class LicenseStatus(StrEnum):
    VALID = "valid"
    SUSPENDED = "suspended"
    REVOKED = "revoked"


class Source(StrEnum):
    MVR = "mvr"
    CLAIMS = "claims"
    VIN = "vin"


class EventType(StrEnum):
    """Canonical driving events; enrichment maps free-text records and disclosures onto these."""

    AT_FAULT_ACCIDENT = "at_fault_accident"
    RECKLESS_DRIVING = "reckless_driving"
    SPEEDING_15_PLUS = "speeding_15_plus"
    SPEEDING_1_TO_14 = "speeding_1_to_14"
    CARELESS_DRIVING = "careless_driving"
    FAILURE_TO_YIELD = "failure_to_yield"
    IMPROPER_PASSING = "improper_passing"
    NON_AT_FAULT_ACCIDENT = "non_at_fault_accident"
    COMPREHENSIVE_CLAIM = "comprehensive_claim"
    DUI = "dui"


# ---------- raw application (intake input) ----------
# The form as submitted: free text, typed however the applicant typed it. Intake normalizes it
# into Applicant and reports missing required fields, so nothing here is required beyond what
# the system itself stamps (case id, application date) and at least one driver.
class RawDisclosure(DomainModel):
    date: str  # as typed, e.g. "06/14/2025"
    description: str  # the applicant's own words


class RawDriver(DomainModel):
    full_name: str | None = None
    date_of_birth: str | None = None
    license_number: str | None = None
    first_licensed: str | None = None  # e.g. "2016"
    disclosures: list[RawDisclosure] | None = None


class RawApplication(DomainModel):
    case_id: NonBlank
    application_date: date  # stamped on submission; anchors the 36-month lookback
    drivers: list[RawDriver] = Field(min_length=1, max_length=2)
    street: str | None = None
    city: str | None = None
    state: str | None = None
    zip: str | None = None
    vin: str | None = None
    annual_mileage: str | None = None  # e.g. "9,000 miles"
    primary_use: str | None = None
    ownership: str | None = None
    anti_theft_devices: str | None = None
    phone: str | None = None
    email: str | None = None


# ---------- applicant (intake output) ----------
class DisclosedEvent(DomainModel):
    event_date: date
    description: NonBlank


class Driver(DomainModel):
    full_name: NonBlank
    date_of_birth: date
    license_number: NonBlank
    year_first_licensed: int
    # Required with no default: an empty list is a disclosure of "nothing", a missing one is not.
    disclosures: list[DisclosedEvent]


class Address(DomainModel):
    street: NonBlank
    city: NonBlank
    state: NonBlank
    garaging_zip: Zip


class Vehicle(DomainModel):
    vin: NonBlank
    annual_mileage: int = Field(ge=0)
    primary_use: PrimaryUse
    ownership: Ownership | None = None
    anti_theft_devices: list[str] | None = None


class Applicant(DomainModel):
    # drivers[0] is the applicant; scope is up to 2 drivers.
    drivers: list[Driver] = Field(min_length=1, max_length=2)
    address: Address
    vehicle: Vehicle
    phone: str | None = None
    email: str | None = None


# ---------- enrichment ----------
class DrivingEvent(DomainModel):
    """A record or disclosure after normalization: the unit points and discrepancies compare."""

    event_date: date
    event_type: EventType


class RecordedEvent(DomainModel):
    event_date: date
    description: NonBlank
    source: Source


class MVRRecord(DomainModel):
    license_number: NonBlank
    license_status: LicenseStatus
    events: list[RecordedEvent] = Field(default_factory=list)


class ClaimRecord(DomainModel):
    claim_date: date
    description: NonBlank
    at_fault: bool


class ClaimsHistory(DomainModel):
    license_number: NonBlank
    claims: list[ClaimRecord] = Field(default_factory=list)


class VehicleRecord(DomainModel):
    vin: NonBlank
    make: NonBlank
    model: NonBlank
    year: int
    value_usd: int = Field(ge=0)
    safety_rating: int = Field(ge=1, le=5)


class EnrichmentResult(DomainModel):
    mvr: list[MVRRecord] = Field(default_factory=list)
    claims: list[ClaimRecord] = Field(default_factory=list)
    vehicle: VehicleRecord | None = None
    not_found: frozenset[Source] = frozenset()
    unavailable: frozenset[Source] = frozenset()


# ---------- eligibility ----------
class DriverHistory(DomainModel):
    """Eligibility input for one driver: license status plus normalized events from both sources."""

    license_number: NonBlank
    license_status: LicenseStatus
    records: list[DrivingEvent] = Field(default_factory=list)
    disclosures: list[DrivingEvent] = Field(default_factory=list)


class DriverEligibility(DomainModel):
    license_number: NonBlank
    points: int = Field(ge=0)
    disqualifiers: list[ReasonCode] = Field(default_factory=list)
    eligible: bool


class EligibilityResult(DomainModel):
    # drivers[0] is the applicant, in the same order as the application.
    drivers: list[DriverEligibility] = Field(min_length=1, max_length=2)
    guard_outcome: GuardOutcome
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    note: str | None = None  # NJ PAIP pointer, set only on a deny


# ---------- risk ----------
class Risk(DomainModel):
    base_score: Score
    adjustment: float = Field(ge=-ADJUSTMENT_BOUND, le=ADJUSTMENT_BOUND)
    adjustment_clamped: bool = False
    final_score: Score
    tier: Tier
    factors: dict[str, float] = Field(default_factory=dict)


# ---------- decision ----------
class Decision(DomainModel):
    outcome: Outcome
    tier: Tier | None = None
    risk_score: Score | None = None
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    rationale: str
    reviewer_checklist: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _tier_matches_outcome(self) -> Self:
        # Risk scoring never runs on a deny; an approve always follows risk scoring.
        if self.outcome is Outcome.DENY and (self.tier is not None or self.risk_score is not None):
            raise ValueError("a deny carries no tier or risk score")
        if self.outcome is Outcome.APPROVE and self.tier is None:
            raise ValueError("an approve requires a tier")
        return self


# ---------- agent failures ----------
class AgentError(DomainModel):
    """An agent that failed after its retries; the escalation route reads these."""

    agent: Agent
    error_type: FailureKind | None  # None: the case budget ran out before any attempt
    attempts: int = Field(ge=0)
    budget_exceeded: bool
    reason_codes: list[ReasonCode] = Field(min_length=1)  # ESCALATED_*, then BUDGET_EXCEEDED
    message: str


# ---------- case record ----------
class CaseRecord(DomainModel):
    case_id: NonBlank
    status: Status = Status.IN_PROGRESS
    applicant: Applicant | None = None
    missing_fields: list[str] = Field(default_factory=list)
    missing_optional_fields: list[str] = Field(default_factory=list)
    enrichment: EnrichmentResult | None = None
    discrepancies: list[DrivingEvent] = Field(default_factory=list)  # unmatched record events
    eligibility: EligibilityResult | None = None
    risk: Risk | None = None
    decision: Decision | None = None
    errors: list[AgentError] = Field(default_factory=list)
