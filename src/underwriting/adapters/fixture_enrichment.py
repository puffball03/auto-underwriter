"""MVR, claims and VIN services backed by JSON fixtures, with simulated latency.

Each source directory holds one record per ``*.json`` file, indexed by the license number or VIN
inside the record (file names are free, since license numbers contain spaces). Records load and
validate once, at construction, so a broken fixture fails at startup rather than mid-case.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from underwriting.domain.models import ClaimsHistory, MVRRecord, Source, VehicleRecord
from underwriting.ports.enrichment import NotFound

# Simulated network latency per lookup, well under the 3s per-lookup timeout.
MVR_LATENCY_S = 0.30
CLAIMS_LATENCY_S = 0.25
VIN_LATENCY_S = 0.15

type Sleeper = Callable[[float], None]


class _FixtureLookup[R: BaseModel]:
    source: Source
    record_type: type[R]

    def __init__(self, directory: Path, *, latency_s: float, sleeper: Sleeper) -> None:
        if not directory.is_dir():
            raise FileNotFoundError(f"{self.source} fixture directory not found: {directory}")
        self._latency_s = latency_s
        self._sleeper = sleeper
        self._records: dict[str, R] = {}
        for path in sorted(directory.glob("*.json")):
            record = self.record_type.model_validate_json(path.read_text())
            key = self._key(record)
            if key in self._records:
                raise ValueError(f"two {self.source} fixtures for {key} (second: {path.name})")
            self._records[key] = record

    def _key(self, record: R) -> str:
        raise NotImplementedError

    def _lookup(self, key: str) -> R | NotFound:
        self._sleeper(self._latency_s)
        record = self._records.get(key)
        return NotFound(source=self.source, key=key) if record is None else record


class FixtureMVRService(_FixtureLookup[MVRRecord]):
    source = Source.MVR
    record_type = MVRRecord

    def __init__(
        self, directory: Path, *, latency_s: float = MVR_LATENCY_S, sleeper: Sleeper = time.sleep
    ) -> None:
        super().__init__(directory, latency_s=latency_s, sleeper=sleeper)

    def _key(self, record: MVRRecord) -> str:
        return record.license_number

    def lookup(self, license_number: str, /) -> MVRRecord | NotFound:
        return self._lookup(license_number)


class FixtureClaimsService(_FixtureLookup[ClaimsHistory]):
    source = Source.CLAIMS
    record_type = ClaimsHistory

    def __init__(
        self,
        directory: Path,
        *,
        latency_s: float = CLAIMS_LATENCY_S,
        sleeper: Sleeper = time.sleep,
    ) -> None:
        super().__init__(directory, latency_s=latency_s, sleeper=sleeper)

    def _key(self, record: ClaimsHistory) -> str:
        return record.license_number

    def lookup(self, license_number: str, /) -> ClaimsHistory | NotFound:
        return self._lookup(license_number)


class FixtureVINService(_FixtureLookup[VehicleRecord]):
    source = Source.VIN
    record_type = VehicleRecord

    def __init__(
        self, directory: Path, *, latency_s: float = VIN_LATENCY_S, sleeper: Sleeper = time.sleep
    ) -> None:
        super().__init__(directory, latency_s=latency_s, sleeper=sleeper)

    def _key(self, record: VehicleRecord) -> str:
        return record.vin

    def lookup(self, vin: str, /) -> VehicleRecord | NotFound:
        return self._lookup(vin)


@dataclass(frozen=True)
class FixtureEnrichmentService:
    """The three fixture services, loaded from ``<root>/mvr``, ``claims`` and ``vin``."""

    mvr: FixtureMVRService
    claims: FixtureClaimsService
    vin: FixtureVINService

    @classmethod
    def from_directory(
        cls, root: Path, *, sleeper: Sleeper = time.sleep
    ) -> "FixtureEnrichmentService":
        return cls(
            mvr=FixtureMVRService(root / "mvr", sleeper=sleeper),
            claims=FixtureClaimsService(root / "claims", sleeper=sleeper),
            vin=FixtureVINService(root / "vin", sleeper=sleeper),
        )
