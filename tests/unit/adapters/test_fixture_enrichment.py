from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from tests.fakes.clock import FakeClock, FakeSleeper
from underwriting.adapters.fixture_enrichment import (
    CLAIMS_LATENCY_S,
    MVR_LATENCY_S,
    VIN_LATENCY_S,
    FixtureClaimsService,
    FixtureEnrichmentService,
    FixtureMVRService,
    FixtureVINService,
)
from underwriting.domain.models import (
    ClaimRecord,
    ClaimsHistory,
    LicenseStatus,
    MVRRecord,
    RecordedEvent,
    Source,
    VehicleRecord,
)
from underwriting.ports.enrichment import ClaimsService, MVRService, NotFound, VINService

START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
LOOKUP_TIMEOUT_S = 3.0  # per-lookup timeout from the reliability table
LICENSE = "K4821 30957 61842"
UNKNOWN_LICENSE = "Z0000 00000 00000"
VIN = "1HGCV1F34MA012345"
UNKNOWN_VIN = "00000000000000000"

MVR = MVRRecord(
    license_number=LICENSE,
    license_status=LicenseStatus.VALID,
    events=[
        RecordedEvent(
            event_date=date(2025, 6, 14),
            description="39:4-98 SPEEDING 1-14 MPH OVER LIMIT",
            source=Source.MVR,
        )
    ],
)
CLAIMS = ClaimsHistory(
    license_number=LICENSE,
    claims=[ClaimRecord(claim_date=date(2025, 1, 5), description="Hail damage", at_fault=False)],
)
VEHICLE = VehicleRecord(
    vin=VIN, make="Honda", model="Accord", year=2021, value_usd=24_500, safety_rating=5
)


def _write(directory: Path, name: str, record: BaseModel) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(record.model_dump_json(indent=2))


def _world(root: Path) -> Path:
    """A fixture root with one MVR, one claims and one VIN record."""
    _write(root / "mvr", "driver.json", MVR)
    _write(root / "claims", "driver.json", CLAIMS)
    _write(root / "vin", "accord.json", VEHICLE)
    return root


def _service(root: Path, sleeper: FakeSleeper | None = None) -> FixtureEnrichmentService:
    return FixtureEnrichmentService.from_directory(
        _world(root), sleeper=sleeper or FakeSleeper(FakeClock(START))
    )


# ---------- MVR ----------
def test_fixture_mvr_satisfies_protocol(tmp_path: Path):
    service: MVRService = _service(tmp_path).mvr

    assert isinstance(service, MVRService)


def test_fixture_mvr_known_license_returns_record(tmp_path: Path):
    assert _service(tmp_path).mvr.lookup(LICENSE) == MVR


def test_fixture_mvr_unknown_license_is_not_found(tmp_path: Path):
    assert _service(tmp_path).mvr.lookup(UNKNOWN_LICENSE) == NotFound(
        source=Source.MVR, key=UNKNOWN_LICENSE
    )


def test_fixture_mvr_lookup_sleeps_its_latency(tmp_path: Path):
    sleeper = FakeSleeper(FakeClock(START))

    _service(tmp_path, sleeper).mvr.lookup(LICENSE)

    assert sleeper.sleeps == pytest.approx([MVR_LATENCY_S])


def test_fixture_mvr_not_found_still_sleeps(tmp_path: Path):
    sleeper = FakeSleeper(FakeClock(START))

    _service(tmp_path, sleeper).mvr.lookup(UNKNOWN_LICENSE)

    assert sleeper.sleeps == pytest.approx([MVR_LATENCY_S])


def test_fixture_mvr_latency_is_configurable(tmp_path: Path):
    sleeper = FakeSleeper(FakeClock(START))
    service = FixtureMVRService(_world(tmp_path) / "mvr", latency_s=1.5, sleeper=sleeper)

    service.lookup(LICENSE)

    assert sleeper.sleeps == pytest.approx([1.5])


# ---------- claims ----------
def test_fixture_claims_satisfies_protocol(tmp_path: Path):
    service: ClaimsService = _service(tmp_path).claims

    assert isinstance(service, ClaimsService)


def test_fixture_claims_known_license_returns_history(tmp_path: Path):
    assert _service(tmp_path).claims.lookup(LICENSE) == CLAIMS


def test_fixture_claims_unknown_license_is_not_found(tmp_path: Path):
    assert _service(tmp_path).claims.lookup(UNKNOWN_LICENSE) == NotFound(
        source=Source.CLAIMS, key=UNKNOWN_LICENSE
    )


def test_fixture_claims_lookup_sleeps_its_latency(tmp_path: Path):
    sleeper = FakeSleeper(FakeClock(START))

    _service(tmp_path, sleeper).claims.lookup(LICENSE)

    assert sleeper.sleeps == pytest.approx([CLAIMS_LATENCY_S])


# ---------- VIN ----------
def test_fixture_vin_satisfies_protocol(tmp_path: Path):
    service: VINService = _service(tmp_path).vin

    assert isinstance(service, VINService)


def test_fixture_vin_known_vin_returns_vehicle(tmp_path: Path):
    assert _service(tmp_path).vin.lookup(VIN) == VEHICLE


def test_fixture_vin_unknown_vin_is_not_found(tmp_path: Path):
    assert _service(tmp_path).vin.lookup(UNKNOWN_VIN) == NotFound(
        source=Source.VIN, key=UNKNOWN_VIN
    )


def test_fixture_vin_lookup_sleeps_its_latency(tmp_path: Path):
    sleeper = FakeSleeper(FakeClock(START))

    _service(tmp_path, sleeper).vin.lookup(VIN)

    assert sleeper.sleeps == pytest.approx([VIN_LATENCY_S])


# ---------- loading ----------
@pytest.mark.parametrize(
    "latency_s",
    [
        pytest.param(MVR_LATENCY_S, id="mvr"),
        pytest.param(CLAIMS_LATENCY_S, id="claims"),
        pytest.param(VIN_LATENCY_S, id="vin"),
    ],
)
def test_default_latency_is_well_under_the_lookup_timeout(latency_s: float):
    # Simulated latency must never trip the 3s per-lookup timeout on its own.
    assert latency_s < LOOKUP_TIMEOUT_S / 2


def test_fixture_service_rejects_two_records_for_one_key(tmp_path: Path):
    _write(tmp_path / "mvr", "first.json", MVR)
    _write(tmp_path / "mvr", "second.json", MVR)

    with pytest.raises(ValueError, match=LICENSE):
        FixtureMVRService(tmp_path / "mvr")


def test_fixture_service_rejects_an_invalid_record_at_load(tmp_path: Path):
    (tmp_path / "vin").mkdir()
    (tmp_path / "vin" / "broken.json").write_text('{"vin": "1HGCV1F34MA012345"}')

    with pytest.raises(ValidationError):
        FixtureVINService(tmp_path / "vin")


def test_fixture_service_ignores_non_json_files(tmp_path: Path):
    _write(tmp_path / "claims", "driver.json", CLAIMS)
    (tmp_path / "claims" / "README.md").write_text("Synthetic claims histories.")

    assert FixtureClaimsService(tmp_path / "claims").lookup(LICENSE) == CLAIMS


def test_fixture_service_missing_directory_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        FixtureMVRService(tmp_path / "nope")
