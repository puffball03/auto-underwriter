from datetime import date

import pytest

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
VIN = "1HGCV1F30LA000001"


class _FakeMVR:
    """Smallest MVRService: pyright checks this signature against the protocol in CI."""

    def lookup(self, license_number: str) -> MVRRecord | NotFound:
        return MVRRecord(license_number=license_number, license_status=LicenseStatus.VALID)


class _FakeClaims:
    def lookup(self, license_number: str) -> ClaimsHistory | NotFound:
        claim = ClaimRecord(claim_date=date(2025, 1, 5), description="hail", at_fault=False)
        return ClaimsHistory(license_number=license_number, claims=[claim])


class _FakeVIN:
    def lookup(self, vin: str) -> VehicleRecord | NotFound:
        return NotFound(source=Source.VIN, key=vin)


# ---------- NotFound ----------
def test_not_found_records_the_key_looked_up():
    assert NotFound(source=Source.MVR, key=LICENSE).key == LICENSE


def test_not_found_records_the_source():
    assert NotFound(source=Source.VIN, key=VIN).source is Source.VIN


# ---------- ServiceError ----------
def test_service_error_is_an_exception():
    assert issubclass(ServiceError, Exception)


def test_service_error_records_the_source():
    assert ServiceError(Source.CLAIMS, "upstream 503").source is Source.CLAIMS


def test_service_error_message_names_the_source():
    assert "claims" in str(ServiceError(Source.CLAIMS, "upstream 503"))


def test_service_error_raises_and_catches_by_type():
    with pytest.raises(ServiceError, match="upstream 503"):
        raise ServiceError(Source.MVR, "upstream 503")


# ---------- service protocols ----------
def test_mvr_service_fake_satisfies_protocol():
    service: MVRService = _FakeMVR()

    assert isinstance(service, MVRService)


def test_claims_service_fake_satisfies_protocol():
    service: ClaimsService = _FakeClaims()

    assert isinstance(service, ClaimsService)


def test_vin_service_fake_satisfies_protocol():
    service: VINService = _FakeVIN()

    assert isinstance(service, VINService)


def test_vin_service_not_found_is_returned_not_raised():
    # not_found is a valid business result (refer), not a failure to retry.
    service: VINService = _FakeVIN()

    result = service.lookup(VIN)

    assert result == NotFound(source=Source.VIN, key=VIN)


def test_claims_history_defaults_to_no_claims():
    assert ClaimsHistory(license_number=LICENSE).claims == []
