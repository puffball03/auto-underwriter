"""Graph: no raw applicant PII reaches any exported trace record, for all nine applications.

The suite's tracing goes through the same ``configure_tracing`` as the CLI, so the redactor
langsmith runs here is the one production uses.
"""

import json
from collections.abc import Callable
from datetime import datetime

import pytest
from opentelemetry.sdk.trace import ReadableSpan

from tests.fakes.repository import InMemoryCaseRepository
from tests.support.fixture_world import APPLICATIONS, deps, raw, stub_llm
from underwriting.graph.build import run_case
from underwriting.tracing.exporter import CourseFormatSpanExporter

Spans = Callable[[], list[ReadableSpan]]
CASES = sorted(path.stem for path in APPLICATIONS.glob("APP-*.json"))


def _pii(case_id: str) -> set[str]:
    """Every PII value in the case's fixture form, with each date of birth also in ISO form."""
    form = json.loads((APPLICATIONS / f"{case_id}.json").read_text())
    values = {form.get(field) for field in ("street", "vin", "phone", "email")}
    for driver in form["drivers"]:
        values |= {driver.get("full_name"), driver.get("license_number")}
        if dob := driver.get("date_of_birth"):
            values |= {dob, datetime.strptime(dob, "%m/%d/%Y").date().isoformat()}
    return {value for value in values if value}


def _exported_text(spans: list[ReadableSpan], case_id: str) -> str:
    exporter = CourseFormatSpanExporter()
    exporter.export(spans)
    attributes = [dict(span.attributes or {}) for span in spans]
    return json.dumps(exporter.records(case_id), default=str) + json.dumps(attributes, default=str)


def _run(case_id: str) -> None:
    form = raw(case_id)
    run_case(form, deps(stub_llm(form), InMemoryCaseRepository()))


@pytest.mark.parametrize("case_id", CASES, ids=CASES)
def test_exported_records_contain_no_raw_fixture_pii(finished_spans: Spans, case_id: str):
    _run(case_id)

    text = _exported_text(finished_spans(), case_id)

    assert sorted(value for value in _pii(case_id) if value in text) == []


def test_exported_records_still_carry_the_case_id(finished_spans: Spans):
    _run("APP-0001")

    text = _exported_text(finished_spans(), "APP-0001")

    assert "APP-0001" in text
