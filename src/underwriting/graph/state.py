"""Graph state: the runtime copy of the case record while a case runs through the graph.

``case`` is what every node upserts to the ``cases`` row. The other fields are runtime only:
the raw form intake reads, the case budget's start on the monotonic clock, and the driver
histories enrichment hands to eligibility.
"""

from pydantic import Field

from underwriting.domain.models import CaseRecord, DomainModel, DriverHistory, RawApplication


class PipelineState(DomainModel):
    case: CaseRecord
    raw: RawApplication
    budget_started_at: float  # monotonic seconds when the case entered the graph
    histories: list[DriverHistory] = Field(default_factory=list)
