"""Phase 6, B1/B3: one heavy operation at a time, two answers waiting at most."""

from __future__ import annotations

import pytest

from src.api.errors import ApiError
from src.api.gate import HeavyGate


@pytest.mark.anyio
async def test_answers_queue_up_to_capacity_and_then_are_refused() -> None:
    gate = HeavyGate(2)

    first, second, third = gate.admit_ask(), gate.admit_ask(), gate.admit_ask()
    with pytest.raises(ApiError) as caught:
        gate.admit_ask()

    assert caught.value.info.code == "QUEUE_FULL"
    assert (first.admitted, second.admitted, third.admitted) == (True, False, False)
    assert [gate.position(t) for t in (first, second, third)] == [0, 1, 2]


@pytest.mark.anyio
async def test_release_admits_the_next_in_order_and_wakes_the_rest() -> None:
    gate = HeavyGate(2)
    gate.admit_ask()
    second, third = gate.admit_ask(), gate.admit_ask()
    second.changed.clear()
    third.changed.clear()

    gate.release()

    assert second.admitted
    assert not third.admitted
    assert second.changed.is_set()
    assert third.changed.is_set()
    assert gate.position(third) == 1
    gate.release()
    gate.release()
    assert gate.running is None


@pytest.mark.anyio
async def test_a_waiting_client_that_leaves_is_withdrawn() -> None:
    gate = HeavyGate(2)
    gate.admit_ask()
    second, third = gate.admit_ask(), gate.admit_ask()

    gate.abandon(second)

    assert gate.waiting == 1
    assert gate.position(third) == 1
    gate.release()
    assert third.admitted


@pytest.mark.anyio
async def test_an_index_build_never_waits_and_blocks_answers() -> None:
    gate = HeavyGate(2)
    assert gate.try_start_index()
    with pytest.raises(ApiError) as caught:
        gate.admit_ask()
    assert caught.value.info.code == "INDEXING"
    assert gate.try_start_index() is False
    gate.release()

    gate.admit_ask()
    assert gate.try_start_index() is False  # an answer is running


@pytest.mark.anyio
async def test_release_without_a_running_operation_is_a_bug() -> None:
    with pytest.raises(RuntimeError):
        HeavyGate(2).release()


def test_a_negative_capacity_is_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        HeavyGate(-1)
