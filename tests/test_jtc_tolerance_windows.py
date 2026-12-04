"""Per-submit path-tolerance windows on the JTC (`submit(..., path_tolerance=[ToleranceWindow(...)])`).

Zach, 2026-12-03: "During the grasp the arm is expected to deviate: use the JTC's variable tolerance checking so a
grasp-phase deviation is not a fault." ros2_control's JTC takes path tolerances per goal (FollowJointTrajectory);
these tests pin the window form of that: a window's tolerance replaces the config's while the submitted trajectory's
clock is inside it, None switches the guard off there, and a malformed window is refused as data.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

from robot_controllers.controllers.joint_trajectory import (
    JointTrajectoryConfig,
    JointTrajectoryController,
    ToleranceWindow,
)

JOINTS = ("shoulder", "elbow")
HOME = (0.0, 0.2)
DT = 0.01


def still(duration_s: float = 2.0) -> JointTrajectory:
    times = np.round(np.arange(0.0, duration_s + DT / 2, DT), 12)
    positions = np.tile(np.array(HOME), (len(times), 1))
    return JointTrajectory(t=times, joint_names=JOINTS, positions=positions, velocities=np.zeros_like(positions))


def pushed(shoulder_deg: float = 0.0) -> JointState:
    position = np.array(HOME) + np.array([math.radians(shoulder_deg), 0.0])
    return JointState(name=JOINTS, position=position, velocity=np.zeros(2))


def controller(path_tolerance_deg: float | None = 1.0) -> JointTrajectoryController:
    tolerance = None if path_tolerance_deg is None else math.radians(path_tolerance_deg)
    return JointTrajectoryController(still(), JointTrajectoryConfig(path_tolerance_rad=tolerance))


def tick_until(jtc: JointTrajectoryController, clock_s: float, state: JointState | None = None) -> None:
    """Tick on the home state until the active clock reaches `clock_s`, then one tick on `state`."""
    on_path = pushed(0.0)
    while jtc.clock_s < clock_s - DT / 2:
        jtc.tick(on_path, DT)
    if state is not None:
        jtc.tick(state, DT)


def submitted(path_tolerance, path_tolerance_deg: float | None = 1.0) -> JointTrajectoryController:
    """A JTC whose next trajectory (started on the next tick) carries `path_tolerance`; one tick switches to it."""
    jtc = controller(path_tolerance_deg)
    answer = jtc.submit(still(), name="grasp", path_tolerance=path_tolerance)
    assert answer.accepted, answer
    jtc.tick(pushed(0.0), DT)  # the switch: the new trajectory's t = 0
    assert jtc.active_name == "grasp" and jtc.clock_s == 0.0
    return jtc


@pytest.mark.parametrize("window_tolerance", [None, math.radians(10.0)])
def test_a_window_loosens_the_guard_and_outside_it_the_config_holds(window_tolerance):
    windows = [ToleranceWindow(start_s=0.5, end_s=1.0, tolerance_rad=window_tolerance)]
    inside = submitted(windows)
    tick_until(inside, 0.7, pushed(3.0))
    assert inside.status == "running", inside.message

    outside = submitted(windows)
    tick_until(outside, 1.2, pushed(3.0))
    assert outside.status == "aborted"
    assert "tolerance 1.00 deg" in outside.message and "window" not in outside.message

    before = submitted(windows)
    tick_until(before, 0.3, pushed(3.0))
    assert before.status == "aborted"


def test_a_window_that_tightens_trips_where_the_config_would_not():
    windows = [ToleranceWindow(0.5, 1.0, math.radians(0.5))]
    tight = submitted(windows)
    tick_until(tight, 0.7, pushed(0.75))
    assert tight.status == "aborted"
    assert "tolerance 0.50 deg, window 0" in tight.message
    assert tight.drain_events()[-1].kind == "aborted"

    config_only = submitted(None)
    tick_until(config_only, 0.7, pushed(0.75))
    assert config_only.status == "running"

    # with the config's guard off, the window is the only check there is
    unchecked = submitted(windows, path_tolerance_deg=None)
    tick_until(unchecked, 0.3, pushed(5.0))
    assert unchecked.status == "running"
    tick_until(unchecked, 0.7, pushed(0.75))
    assert unchecked.status == "aborted" and "window 0" in unchecked.message


def test_overlapping_windows_first_match_wins_and_the_message_names_its_index():
    windows = [
        ToleranceWindow(0.0, 0.2, None),
        ToleranceWindow(0.5, 1.0, math.radians(2.0)),
        ToleranceWindow(0.5, 1.5, None),
    ]
    jtc = submitted(windows)
    tick_until(jtc, 0.7, pushed(3.0))
    assert jtc.status == "aborted" and "tolerance 2.00 deg, window 1" in jtc.message

    later = submitted(windows)
    tick_until(later, 1.2, pushed(3.0))  # only window 2 covers 1.2 s
    assert later.status == "running"


def test_per_joint_and_mapping_tolerances():
    per_joint = submitted([ToleranceWindow(0.0, 1.0, (math.radians(5.0), math.radians(0.1)))])
    tick_until(per_joint, 0.5, pushed(3.0))
    assert per_joint.status == "running"
    by_name = submitted([ToleranceWindow(0.0, 1.0, {"elbow": 0.1, "shoulder": math.radians(2.0)})])
    tick_until(by_name, 0.5, pushed(3.0))
    assert by_name.status == "aborted" and "shoulder" in by_name.message and "2.00 deg" in by_name.message


def test_the_hold_after_the_end_uses_the_config():
    jtc = submitted([ToleranceWindow(0.0, 100.0, None)])
    tick_until(jtc, 1.5, pushed(3.0))
    assert jtc.status == "running"
    tick_until(jtc, 2.5, pushed(3.0))
    assert jtc.status == "aborted" and "window" not in jtc.message


BAD_WINDOWS = {
    "end before start": [ToleranceWindow(1.0, 0.5, None)],
    "nan start": [ToleranceWindow(math.nan, 0.5, None)],
    "infinite end": [ToleranceWindow(0.0, math.inf, None)],
    "nan tolerance": [ToleranceWindow(0.0, 0.5, math.nan)],
    "negative tolerance": [ToleranceWindow(0.0, 0.5, -0.1)],
    "wrong joint count": [ToleranceWindow(0.0, 0.5, (0.1, 0.1, 0.1))],
    "unknown joint": [ToleranceWindow(0.0, 0.5, {"shoulder": 0.1, "wrist": 0.1})],
    "missing joint": [ToleranceWindow(0.0, 0.5, {"shoulder": 0.1})],
    "not a window": [(0.0, 0.5, None)],
    "a bare window": ToleranceWindow(0.0, 0.5, None),
}


@pytest.mark.parametrize("windows", BAD_WINDOWS.values(), ids=BAD_WINDOWS.keys())
def test_a_bad_window_refuses_the_submit_and_changes_nothing(windows):
    jtc = controller(1.0)
    twin = controller(1.0)
    tick_until(jtc, 0.3)
    tick_until(twin, 0.3)
    answer = jtc.submit(still(1.0), at_s=0.5, name="grasp", path_tolerance=windows)
    assert not answer.accepted and answer.reason == "bad_tolerance", answer
    assert answer.detail
    assert jtc.pending is None
    (event,) = jtc.drain_events()
    assert (event.kind, event.name, event.reason) == ("refused", "grasp", "bad_tolerance")
    for _ in range(100):
        command, _ = jtc.tick(pushed(0.0), DT)
        expected, _ = twin.tick(pushed(0.0), DT)
        np.testing.assert_array_equal(command.position, expected.position)
    assert jtc.active_name == "" and jtc.status == twin.status


def test_windows_start_at_the_pending_switch_on_its_own_clock():
    windows = [ToleranceWindow(0.0, 0.3, None)]

    early = controller(1.0)
    assert early.submit(still(), at_s=1.0, name="grasp", path_tolerance=windows).accepted
    tick_until(early, 0.1, pushed(3.0))  # the active trajectory's clock: the window is not on yet
    assert early.status == "aborted" and early.active_name == ""

    switched = controller(1.0)
    assert switched.submit(still(), at_s=1.0, name="grasp", path_tolerance=windows).accepted
    tick_until(switched, 0.99)
    switched.tick(pushed(3.0), DT)  # crosses 1.0: the new clock is ~0
    switched.tick(pushed(3.0), DT)
    assert switched.active_name == "grasp" and switched.clock_s < 0.3
    assert switched.status == "running", switched.message
    tick_until(switched, 0.4, pushed(3.0))
    assert switched.status == "aborted" and "tolerance 1.00 deg" in switched.message


def test_a_replaced_pending_takes_its_windows_with_it():
    jtc = controller(1.0)
    assert jtc.submit(still(), at_s=0.5, name="loose", path_tolerance=[ToleranceWindow(0.0, 1.0, None)]).accepted
    assert jtc.submit(still(), at_s=0.5, name="plain").accepted
    tick_until(jtc, 0.5)
    jtc.tick(pushed(0.0), DT)
    assert jtc.active_name == "plain"
    tick_until(jtc, 0.3, pushed(3.0))
    assert jtc.status == "aborted"


def test_replace_input_and_the_constructor_take_windows_too():
    windows = [ToleranceWindow(0.0, 1.0, None)]
    config = JointTrajectoryConfig(path_tolerance_rad=math.radians(1.0))
    built = JointTrajectoryController(still(), config, path_tolerance=windows)
    tick_until(built, 0.5, pushed(3.0))
    assert built.status == "running"

    replaced = controller(1.0)
    replaced.replace_input(still(), path_tolerance=windows)
    tick_until(replaced, 0.5, pushed(3.0))
    assert replaced.status == "running"
    replaced.replace_input(still())  # a load without windows drops them
    tick_until(replaced, 0.5, pushed(3.0))
    assert replaced.status == "aborted"

    with pytest.raises(ValueError, match="path_tolerance"):
        controller(1.0).replace_input(still(), path_tolerance=[ToleranceWindow(1.0, 0.0, None)])
    with pytest.raises(ValueError, match="path_tolerance"):
        JointTrajectoryController(still(), config, path_tolerance=[ToleranceWindow(0.0, 1.0, (0.1,) * 3)])


def test_no_windows_and_no_config_guard_is_unchanged():
    plain, windowless = controller(None), controller(None)
    assert windowless.submit(still(), name="a", path_tolerance=None).accepted
    assert plain.submit(still(), name="a").accepted
    for k in range(250):
        state = pushed(30.0 if k % 7 else 0.0)
        a, _ = plain.tick(state, DT)
        b, _ = windowless.tick(state, DT)
        np.testing.assert_array_equal(a.position, b.position)
        np.testing.assert_array_equal(a.velocity, b.velocity)
    assert plain.status == windowless.status == "done"
    empty = controller(None)
    assert empty.submit(still(), name="a", path_tolerance=()).accepted
