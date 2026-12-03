"""Enrichment ports: MVR, claims and VIN lookups.

A lookup returns the record or ``NotFound`` (a valid business result, never retried) and raises
``ServiceError`` when the service itself fails (retried by the retry layer).
"""

from typing import Protocol, runtime_checkable

from underwriting.domain.models import (
    ClaimsHistory,
    DomainModel,
    MVRRecord,
    NonBlank,
    Source,
    VehicleRecord,
)


class NotFound(DomainModel):
    source: Source
    key: NonBlank  # the license number or VIN that was looked up


class ServiceError(Exception):
    def __init__(self, source: Source, message: str) -> None:
        super().__init__(f"{source} lookup failed: {message}")
        self.source = source


@runtime_checkable
class MVRService(Protocol):
    def lookup(self, license_number: str, /) -> MVRRecord | NotFound: ...


@runtime_checkable
class ClaimsService(Protocol):
    def lookup(self, license_number: str, /) -> ClaimsHistory | NotFound: ...


@runtime_checkable
class VINService(Protocol):
    def lookup(self, vin: str, /) -> VehicleRecord | NotFound: ...
