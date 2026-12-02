"""Suite-wide pytest configuration.

Fixtures shared by every test package live here. Fakes live in ``tests/fakes``.
"""

import pytest


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    # pytest exits 5 when nothing is collected or everything is deselected. That is the
    # normal state of a marker-filtered run (e.g. `-m slow` before any slow test exists),
    # so treat it as success rather than failing CI and the pre-commit hook.
    if exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED:
        session.exitstatus = pytest.ExitCode.OK
