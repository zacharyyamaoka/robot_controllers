"""Acceptance J6 (status for the layer above, readable as data) and J8 (report and wait).

J6: status (running / done / aborted), clock_s, time_remaining_s, active_name, pending (name, at_s) or None, and
drain_events() -> small frozen dataclasses (activated, replaced, refused, done, aborted) since the last call.
J8: when the active trajectory ends with nothing pending the controller holds its last sample at rest and reports
done. After an abort, submit with at_s is refused ("aborted"); submit with at_s=None is accepted, as replace_input.

Stock semantics checked: https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html
(after the last waypoint its position is held until new commands arrive; ros2's JTC takes a new goal after aborting
one). ARCHITECTURE D9: report and wait is safe by construction.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from test_acceptance_submit_common import EVENT_KINDS, cruise, jtc, kinds, measured, oracle, run, tick


def test_status_fields_are_readable_while_running():
    """J6: status, clock_s, time_remaining_s, active_name and pending read as plain data."""
    controller = jtc(cruise(duration_s=2.0))
    run(controller, 51)  # clock 0.50
    assert controller.status == "running"
    assert controller.clock_s == pytest.approx(0.5)
    assert controller.time_remaining_s == pytest.approx(1.5)
    assert isinstance(controller.active_name, str)
    assert controller.pending is None


def test_time_remaining_is_zero_once_done():
    """J6: time_remaining_s never goes negative: 0 from the end on."""
    controller = jtc(cruise(duration_s=0.5))
    run(controller, 80)
    assert controller.status == "done"
    assert controller.time_remaining_s == 0.0


def test_pending_reports_name_and_at_s():
    """J6: pending is (name, at_s) while one waits, None once it activates."""
    controller = jtc()
    run(controller, 10)
    controller.submit(cruise(start=0.3), at_s=0.6, name="next")
    assert controller.pending == ("next", pytest.approx(0.6))
    run(controller, 52)  # clock 0.61
    assert controller.pending is None
    assert controller.active_name == "next"


def test_events_are_frozen_dataclasses_with_kind_and_name_and_drain_empties():
    """J6: drain_events() returns small frozen dataclasses with at least kind and name, only those since the last
    call."""
    controller = jtc()
    run(controller, 10)
    controller.submit(cruise(start=0.3), at_s=0.6, name="next")
    run(controller, 60)
    events = controller.drain_events()
    assert events, "the activation must be reported"
    for event in events:
        assert dataclasses.is_dataclass(event)
        assert event.kind in EVENT_KINDS
        assert isinstance(event.name, str)
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.kind = "x"  # type: ignore[misc]
    assert ("activated", "next") in kinds(events)
    assert controller.drain_events() == []


def test_activated_fires_once_on_the_crossing_tick():
    """J6: exactly one activated event, on the tick the switch happens, not before."""
    controller = jtc()
    run(controller, 10)
    controller.submit(cruise(start=0.3), at_s=0.6, name="next")
    run(controller, 50)  # clock 0.59
    assert ("activated", "next") not in kinds(controller.drain_events())
    tick(controller)  # 0.60
    tick(controller)
    assert kinds(controller.drain_events()).count(("activated", "next")) == 1


def test_replaced_and_refused_are_reported():
    """J6: replacing a pending one emits replaced (naming the one dropped); a refusal emits refused (naming the
    refused submit)."""
    controller = jtc()
    run(controller, 10)
    controller.submit(cruise(start=0.4), at_s=0.8, name="first")
    controller.submit(cruise(start=0.3), at_s=0.6, name="second")
    controller.submit(cruise(), at_s=0.01, name="late")
    happened = kinds(controller.drain_events())
    assert ("replaced", "first") in happened
    assert ("refused", "late") in happened


def test_done_is_reported_once_and_the_end_is_held_at_rest():
    """J8: the active one ends with nothing pending: hold its last sample at rest, status done, one done event."""
    trajectory = cruise(duration_s=0.5)
    controller = jtc(trajectory)
    commands = run(controller, 100)
    for command in commands[51:]:
        np.testing.assert_array_equal(command.position, trajectory.positions[-1])
        np.testing.assert_array_equal(command.velocity, [0.0, 0.0])
    assert controller.status == "done"
    assert [kind for kind, _ in kinds(controller.drain_events())].count("done") == 1


def test_aborted_is_reported_as_a_status_and_an_event():
    """J6: the path-tolerance abort shows as status aborted and an aborted event."""
    controller = jtc(path_tolerance_rad=0.05)
    tick(controller)
    tick(controller, state=measured((0.4, 0.2)))
    assert controller.status == "aborted"
    assert "aborted" in [kind for kind, _ in kinds(controller.drain_events())]


def test_after_an_abort_a_timed_submit_is_refused_aborted():
    """J8: after an abort, submit with at_s is refused with reason aborted (there is no running clock to time it on)."""
    controller = jtc(path_tolerance_rad=0.05)
    tick(controller)
    tick(controller, state=measured((0.4, 0.2)))
    result = controller.submit(cruise(start=0.4), at_s=controller.clock_s + 0.1, name="timed")
    assert result.accepted is False
    assert result.reason == "aborted"
    assert controller.pending is None


def test_after_an_abort_a_submit_now_is_accepted_as_replace_input():
    """J8: after an abort, submit(at_s=None) is accepted and runs from the next tick at t = 0, running again."""
    controller = jtc(path_tolerance_rad=0.05)
    tick(controller)
    tick(controller, state=measured((0.4, 0.2)))
    recovery = cruise(speed=-0.2, start=0.4)
    result = controller.submit(recovery, name="recover")
    assert result.accepted is True
    command = tick(controller, state=measured((0.4, 0.2)))
    np.testing.assert_allclose(command.position, oracle(recovery, 0.0)[0], atol=1e-12)
    assert controller.status == "running"
    assert controller.active_name == "recover"
