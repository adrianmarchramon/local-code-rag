"""Suite-wide fixtures.

Every test runs inside a :class:`NetworkGuard`: an attempt to reach a non-loopback host
fails the test at teardown, even when the code under test catches the exception.
"""

import os
from collections.abc import Iterator

import pytest

from src.network_guard import NetworkGuard

# Phase 4 safety net: if anything in the test process ever imports onnxruntime, its native
# telemetry is already off. The real control is src/retrieval/ort_loader.py, which forces it.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"


@pytest.fixture(autouse=True)
def network_guard() -> Iterator[NetworkGuard]:
    """Run the test under a guard and assert that nothing tried to leave the machine."""
    with NetworkGuard() as guard:
        yield guard
    assert guard.violations == (), f"external network access attempted: {guard.violations}"


@pytest.fixture
def anyio_backend() -> str:
    """Phase 6: async tests (``@pytest.mark.anyio``) run on asyncio only (trio is not installed)."""
    return "asyncio"
