#!/usr/bin/env python
"""``AsyncCall`` joins within the bound its caller names, so the join takes no default that could silently apply
another call's bound; a call still running past it raises."""

import threading
import time

import pytest

from halo.weight_sync.clients.server_calls import AsyncCall, wait_for_calls


def test_a_wait_names_its_own_bound():
    call = AsyncCall(lambda: 1, name="probe")
    with pytest.raises(TypeError):
        call.wait()
    call.wait(timeout=5)
    assert call.result == 1


def test_a_call_still_running_past_its_bound_raises_and_an_error_is_reraised():
    release = threading.Event()
    blocked = AsyncCall(release.wait, name="/update_weights")
    with pytest.raises(TimeoutError, match="/update_weights still blocked after 0s"):
        blocked.wait(timeout=0.05)
    release.set()

    def fail():
        raise RuntimeError("engine rejected the chunk")

    with pytest.raises(RuntimeError, match="engine rejected the chunk"):
        AsyncCall(fail).wait(timeout=5)


def test_a_wait_returns_within_a_few_milliseconds_of_the_last_call_finishing():
    """Every chunk of a group's sync waits through this poll, so its period is paid once per chunk."""
    calls = [AsyncCall(lambda: time.sleep(0.02), name="declare"), AsyncCall(lambda: None, name="send")]
    started = time.monotonic()

    wait_for_calls(calls, timeout=5)

    assert time.monotonic() - started < 0.08


class _FinishedBeforeRegistration:
    """A call that recorded its result before ``wait_for_calls`` could register a condition, so it notifies nobody:
    ``_run`` claims ``_done`` and clears its waiters in the same critical section. Its thread outlives the result."""

    name = "declare"
    error = None

    def is_alive(self) -> bool:
        return True

    def _register_waiter(self, cond) -> bool:
        return True


def test_a_call_finished_before_its_registration_costs_no_poll_period():
    """The registration's return says the completion already happened, so the wait must not enter on the strength of
    a thread still winding down; it would spend a whole poll period on a call that is done."""
    started = time.monotonic()

    wait_for_calls([_FinishedBeforeRegistration()], timeout=0.2)

    assert time.monotonic() - started < 0.05


def test_an_error_recorded_before_registration_is_still_raised():
    """That call's error is final, so dropping it from the calls still being waited on cannot drop what it raised."""

    class FinishedWithError(_FinishedBeforeRegistration):
        error = RuntimeError("engine rejected the chunk")

    with pytest.raises(RuntimeError, match="engine rejected the chunk"):
        wait_for_calls([FinishedWithError()], timeout=0.2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
