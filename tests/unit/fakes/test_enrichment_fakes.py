from datetime import date

import pytest

from tests.fakes.enrichment import FakeClaims, FakeMVR, FakeVIN
from underwriting.domain.models import (
    ClaimRecord,
    ClaimsHistory,
    LicenseStatus,
    MVRRecord,
    Source,
    VehicleRecord,
)
from underwriting.ports.enrichment import (
    ClaimsService,
    MVRService,
    NotFound,
    ServiceError,
    VINService,
)

LICENSE = "D1234 56789 01234"
UNKNOWN_LICENSE = "X0000 00000 00000"
VIN = "1HGCV1F30LA000001"

MVR = MVRRecord(license_number=LICENSE, license_status=LicenseStatus.VALID)
CLAIMS = ClaimsHistory(
    license_number=LICENSE,
    claims=[ClaimRecord(claim_date=date(2025, 1, 5), description="hail", at_fault=False)],
)
VEHICLE = VehicleRecord(
    vin=VIN, make="Honda", model="Accord", year=2020, value_usd=24_000, safety_rating=5
)


# ---------- protocol conformance ----------
def test_fake_mvr_satisfies_protocol():
    service: MVRService = FakeMVR({LICENSE: MVR})

    assert isinstance(service, MVRService)


def test_fake_claims_satisfies_protocol():
    service: ClaimsService = FakeClaims({LICENSE: CLAIMS})

    assert isinstance(service, ClaimsService)


def test_fake_vin_satisfies_protocol():
    service: VINService = FakeVIN({VIN: VEHICLE})

    assert isinstance(service, VINService)


# ---------- found ----------
def test_fake_mvr_known_license_returns_record():
    assert FakeMVR({LICENSE: MVR}).lookup(LICENSE) == MVR


def test_fake_claims_known_license_returns_history():
    assert FakeClaims({LICENSE: CLAIMS}).lookup(LICENSE) == CLAIMS


def test_fake_vin_known_vin_returns_vehicle():
    assert FakeVIN({VIN: VEHICLE}).lookup(VIN) == VEHICLE


# ---------- not_found mode ----------
def test_fake_mvr_unknown_license_returns_not_found():
    assert FakeMVR({}).lookup(UNKNOWN_LICENSE) == NotFound(source=Source.MVR, key=UNKNOWN_LICENSE)


def test_fake_claims_unknown_license_returns_not_found():
    assert FakeClaims({}).lookup(LICENSE) == NotFound(source=Source.CLAIMS, key=LICENSE)


def test_fake_vin_unknown_vin_returns_not_found():
    assert FakeVIN({}).lookup(VIN) == NotFound(source=Source.VIN, key=VIN)


# ---------- ServiceError mode ----------
def test_fake_lookup_always_failing_key_raises_service_error():
    service = FakeClaims({LICENSE: CLAIMS}, always_fail={LICENSE})

    with pytest.raises(ServiceError):
        service.lookup(LICENSE)


def test_fake_lookup_service_error_names_its_source():
    service = FakeVIN({VIN: VEHICLE}, always_fail={VIN})

    with pytest.raises(ServiceError, match="vin"):
        service.lookup(VIN)


def test_fake_lookup_fails_given_times_then_succeeds():
    # Two failures then success: the shape a retry test needs for "attempt 3 succeeds".
    service = FakeMVR({LICENSE: MVR}, fail_times={LICENSE: 2})
    with pytest.raises(ServiceError):
        service.lookup(LICENSE)
    with pytest.raises(ServiceError):
        service.lookup(LICENSE)

    result = service.lookup(LICENSE)

    assert result == MVR


def test_fake_lookup_failure_mode_only_affects_its_key():
    service = FakeMVR({LICENSE: MVR}, always_fail={UNKNOWN_LICENSE})

    assert service.lookup(LICENSE) == MVR


# ---------- call recording ----------
def test_fake_lookup_records_every_key_looked_up():
    service = FakeMVR({LICENSE: MVR})

    service.lookup(LICENSE)
    service.lookup(UNKNOWN_LICENSE)

    assert service.lookups == [LICENSE, UNKNOWN_LICENSE]


def test_fake_lookup_records_failed_attempts():
    # Retry tests count attempts per source, so a raising lookup still counts.
    service = FakeClaims({LICENSE: CLAIMS}, always_fail={LICENSE})
    with pytest.raises(ServiceError):
        service.lookup(LICENSE)

    attempts = service.lookups

    assert attempts == [LICENSE]
