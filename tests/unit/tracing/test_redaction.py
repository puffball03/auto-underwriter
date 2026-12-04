"""PII redaction: the one callable langsmith runs over every span's inputs and outputs.

Name, date of birth, street address, license number, VIN, phone and email are replaced by a
salted SHA-256 digest (first 12 hex characters) before any span reaches an exporter. The same
value always gets the same digest under one salt, so records stay joinable without the raw value.
"""

import hashlib
import json
from datetime import date

import pytest
from pydantic import BaseModel

from underwriting.tracing.redaction import PII_FIELDS, SALT_VAR, Redactor

SALT = "test-salt"
VIN = "1HGCV1F34MA012345"
NAME = "Dana Whitfield"


def _digest(value: str, salt: str = SALT) -> str:
    return "sha256:" + hashlib.sha256((salt + value).encode()).hexdigest()[:12]


class _Driver(BaseModel):
    full_name: str
    date_of_birth: date


# ---------- digest ----------
def test_digest_is_the_salted_sha256_prefix():
    assert Redactor(SALT).digest(VIN) == _digest(VIN)


def test_digest_keeps_twelve_hex_characters():
    assert len(Redactor(SALT).digest(VIN).removeprefix("sha256:")) == 12


def test_digest_of_the_same_value_is_stable():
    assert Redactor(SALT).digest(VIN) == Redactor(SALT).digest(VIN)


def test_digest_changes_with_the_salt():
    assert Redactor(SALT).digest(VIN) != Redactor("other-salt").digest(VIN)


# ---------- fields ----------
@pytest.mark.parametrize("field", sorted(PII_FIELDS), ids=sorted(PII_FIELDS))
def test_redactor_replaces_each_pii_field_with_its_digest(field: str):
    assert Redactor(SALT)({field: "raw value"}) == {field: _digest("raw value")}


def test_redactor_covers_name_dob_address_license_vin_phone_and_email():
    assert {
        "full_name",
        "date_of_birth",
        "street",
        "license_number",
        "vin",
        "phone",
        "email",
    } == PII_FIELDS


def test_redactor_leaves_other_fields_unchanged():
    assert Redactor(SALT)({"annual_mileage": "9,000 miles"}) == {"annual_mileage": "9,000 miles"}


def test_redactor_leaves_a_missing_pii_value_as_none():
    assert Redactor(SALT)({"phone": None}) == {"phone": None}


def test_redactor_reaches_into_nested_lists_and_dicts():
    payload = {"applicant": {"drivers": [{"full_name": NAME}]}}

    redacted = Redactor(SALT)(payload)

    assert redacted["applicant"]["drivers"][0]["full_name"] == _digest(NAME)


def test_redactor_digests_a_date_by_its_iso_form():
    assert Redactor(SALT)({"date_of_birth": date(1984, 3, 14)}) == {
        "date_of_birth": _digest("1984-03-14")
    }


def test_redactor_redacts_a_pydantic_model():
    payload = {"driver": _Driver(full_name=NAME, date_of_birth=date(1984, 3, 14))}

    redacted = Redactor(SALT)(payload)

    assert redacted["driver"]["full_name"] == _digest(NAME)


def test_redactor_does_not_mutate_its_input():
    payload = {"vehicle": {"vin": VIN}}

    Redactor(SALT)(payload)

    assert payload == {"vehicle": {"vin": VIN}}


# ---------- strings ----------
def test_redactor_redacts_json_inside_a_string():
    # LLM spans carry the prompt as message text that is itself JSON.
    payload = {"messages": [{"role": "user", "content": json.dumps({"vin": VIN})}]}

    redacted = Redactor(SALT)(payload)

    assert VIN not in json.dumps(redacted)


def test_redactor_replaces_a_known_value_in_free_text():
    redactor = Redactor(SALT)
    redactor({"full_name": NAME})

    redacted = redactor({"rationale": f"{NAME} has a clean record."})

    assert redacted == {"rationale": f"{_digest(NAME)} has a clean record."}


def test_redactor_leaves_plain_text_without_pii_unchanged():
    assert Redactor(SALT)({"rationale": "Clean record."}) == {"rationale": "Clean record."}


# ---------- salt ----------
def test_from_env_uses_the_salt_variable():
    assert Redactor.from_env({SALT_VAR: SALT}).digest(VIN) == _digest(VIN)


def test_from_env_without_a_salt_still_hides_the_value():
    assert VIN not in Redactor.from_env({}).digest(VIN)
