"""PII redaction for traces: the one callable langsmith runs over every span's inputs and outputs.

``configure_tracing`` hands a ``Redactor`` to the langsmith client as both ``hide_inputs`` and
``hide_outputs``, so redaction happens before a run becomes an OpenTelemetry span and before any
exporter sees it. Each PII field's value is replaced by a salted SHA-256 digest (the first 12
hex characters): the same value always gets the same digest under one salt, so records stay
joinable without exposing the value.

Three places are covered:
- PII fields by name, anywhere in nested dicts, lists and pydantic models;
- JSON inside strings (LLM prompts are message text that is itself JSON);
- values already seen under a PII field, wherever they reappear in free text.
"""

import hashlib
import json
import os
import secrets
import threading
from collections.abc import Mapping
from datetime import date
from typing import Any

from pydantic import BaseModel

PII_FIELDS = frozenset(
    {"full_name", "date_of_birth", "street", "license_number", "vin", "phone", "email"}
)
SALT_VAR = "TRACE_REDACTION_SALT"
_PREFIX = "sha256:"


class Redactor:
    def __init__(self, salt: str) -> None:
        self._salt = salt
        self._known: dict[str, str] = {}  # raw value → digest, longest replaced first
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> "Redactor":
        """Salt from ``TRACE_REDACTION_SALT``; without it, a random salt for this process."""
        return cls(environ.get(SALT_VAR) or secrets.token_hex(16))

    def digest(self, value: str) -> str:
        return _PREFIX + hashlib.sha256((self._salt + value).encode()).hexdigest()[:12]

    def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._walk(payload, field=None)

    def _walk(self, value: Any, *, field: str | None) -> Any:
        if isinstance(value, BaseModel):
            value = value.model_dump(mode="json")
        if isinstance(value, Mapping):
            return {key: self._walk(item, field=str(key)) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return [self._walk(item, field=field) for item in value]
        if field in PII_FIELDS and isinstance(value, str | date):
            return self._hide(value.isoformat() if isinstance(value, date) else value)
        if isinstance(value, str):
            return self._text(value)
        return value

    def _hide(self, raw: str) -> str:
        if raw.startswith(_PREFIX):
            return raw  # already a digest
        hidden = self.digest(raw)
        with self._lock:
            self._known[raw] = hidden
        return hidden

    def _text(self, text: str) -> str:
        stripped = text.lstrip()
        if stripped[:1] in ("{", "["):
            try:
                parsed = json.loads(text)
            except ValueError:
                pass
            else:
                return json.dumps(self._walk(parsed, field=None), indent=2)
        with self._lock:
            known = sorted(self._known.items(), key=lambda pair: len(pair[0]), reverse=True)
        for raw, hidden in known:
            if raw in text:
                text = text.replace(raw, hidden)
        return text
