"""Enrichment fakes keyed by license number or VIN.

Modes per key: found (in ``records``), not found (absent), ``always_fail`` (raises ServiceError
every time) and ``fail_times`` (raises that many times, then answers). Every lookup is recorded,
including failed ones, so retry tests can count attempts per source.
"""

from collections.abc import Collection, Mapping

from underwriting.domain.models import ClaimsHistory, MVRRecord, Source, VehicleRecord
from underwriting.ports.enrichment import NotFound, ServiceError


class _FakeLookup[R]:
    source: Source

    def __init__(
        self,
        records: Mapping[str, R],
        *,
        always_fail: Collection[str] = (),
        fail_times: Mapping[str, int] | None = None,
    ) -> None:
        self._records = dict(records)
        self._always_fail = frozenset(always_fail)
        self._failures_left = dict(fail_times or {})
        self.lookups: list[str] = []

    def _lookup(self, key: str) -> R | NotFound:
        self.lookups.append(key)
        if key in self._always_fail:
            raise ServiceError(self.source, f"injected failure for {key}")
        if self._failures_left.get(key, 0) > 0:
            self._failures_left[key] -= 1
            raise ServiceError(self.source, f"injected failure for {key}")
        if key not in self._records:
            return NotFound(source=self.source, key=key)
        return self._records[key]


class FakeMVR(_FakeLookup[MVRRecord]):
    source = Source.MVR

    def lookup(self, license_number: str) -> MVRRecord | NotFound:
        return self._lookup(license_number)


class FakeClaims(_FakeLookup[ClaimsHistory]):
    source = Source.CLAIMS

    def lookup(self, license_number: str) -> ClaimsHistory | NotFound:
        return self._lookup(license_number)


class FakeVIN(_FakeLookup[VehicleRecord]):
    source = Source.VIN

    def lookup(self, vin: str) -> VehicleRecord | NotFound:
        return self._lookup(vin)
