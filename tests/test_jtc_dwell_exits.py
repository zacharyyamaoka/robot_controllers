"""Per-submit dwell exits on the JTC (`submit(..., dwell_exits=[DwellExit(...)])`, `tick(state, dt, signals=...)`).

Zach, 2026-12-03 (pick20 behaviour trees): "open and close the claw as fast as possible"; the coordinator's next leg: "Make the
close end on the gripper's stall/object-detected signal instead of a fixed wait". A trajectory's close is a dwell at rest; a
DwellExit names that window and a signal condition (robot_msgs' SignalCondition, data): while the clock is inside the
window and the condition holds on the tick's signals, the clock jumps to the window's end. The arm is at rest across the
window, so the jump moves no joint; every time the layer above reads on the controller's clock (a decision at the end of
the close) simply comes sooner. UR's "Move until" and KUKA's interrupt-on-input are the prior art (a guarded wait).
"""

from __future__ import annotations

import numpy as np
import pytest
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory
from robot_msgs.trajectory.conditional_joint_trajectory import SignalCondition

from robot_controllers.controllers.joint_trajectory import DwellExit, JointTrajectoryController

JOINTS = ("shoulder", "elbow")
DT = 0.01
GRIPPED = SignalCondition("gripper_closed_for_s", ">=", 0.04)


def move_dwell_move() -> JointTrajectory:
    """0 -> 1 s: shoulder 0 -> 0.5 rad; 1 -> 2 s: at rest (the close); 2 -> 3 s: shoulder 0.5 -> 1.0 rad."""
    t = np.round(np.arange(0.0, 3.0 + DT / 2, DT), 12)
    shoulder = np.interp(t, [0.0, 1.0, 2.0, 3.0], [0.0, 0.5, 0.5, 1.0])
    positions = np.stack([shoulder, np.full_like(t, 0.2)], axis=1)
    return JointTrajectory(t=t, joint_names=JOINTS, positions=positions)


def at(position) -> JointState:
    return JointState(name=JOINTS, position=np.asarray(position, float), velocity=np.zeros(2))


def running(exits) -> JointTrajectoryController:
    trajectory = move_dwell_move()
    jtc = JointTrajectoryController(trajectory)
    answer = jtc.submit(trajectory, name="pick", dwell_exits=exits)
    assert answer.accepted, answer
    jtc.tick(at(trajectory.positions[0]), DT)
    return jtc


def test_the_dwell_ends_on_the_signal_and_the_clock_jumps_to_its_end_without_moving_a_joint():
    jtc = running([DwellExit(1.0, 2.0, GRIPPED)])
    while jtc.clock_s < 1.2 - DT / 2:
        jtc.tick(at([0.5, 0.2]), DT, signals={"gripper_closed_for_s": -1.0})
    assert 1.15 < jtc.clock_s < 1.25  # not gripped yet: the dwell runs on
    before, _ = jtc.tick(at([0.5, 0.2]), DT, signals={"gripper_closed_for_s": 0.05})
    assert jtc.clock_s == pytest.approx(2.0, abs=1e-9)
    assert np.allclose(before.position, [0.5, 0.2])  # the jump moved nothing
    after, _ = jtc.tick(at([0.5, 0.2]), DT, signals={"gripper_closed_for_s": 0.06})
    assert after.position[0] > 0.5  # and the lift goes on from the window's end
    assert any(event.kind == "dwell_ended" for event in jtc.drain_events())


def test_without_signals_or_outside_its_window_nothing_jumps():
    jtc = running([DwellExit(1.0, 2.0, GRIPPED)])
    for _ in range(50):  # 0.5 s of the move: the condition holds but the clock is not in the window
        jtc.tick(at([0.2, 0.2]), DT, signals={"gripper_closed_for_s": 1.0})
    assert jtc.clock_s == pytest.approx(0.50, abs=1e-6)
    jtc2 = running([DwellExit(1.0, 2.0, GRIPPED)])
    while jtc2.clock_s < 1.5:
        jtc2.tick(at([0.5, 0.2]), DT)  # no signals given: a plain JTC
    assert jtc2.clock_s == pytest.approx(1.5, abs=DT)


def test_a_window_over_motion_is_refused_as_data():
    trajectory = move_dwell_move()
    jtc = JointTrajectoryController(trajectory)
    answer = jtc.submit(trajectory, name="pick", dwell_exits=[DwellExit(0.5, 1.5, GRIPPED)])
    assert not answer.accepted and answer.reason == "bad_dwell_exit"
    answer = jtc.submit(trajectory, name="pick", dwell_exits=[DwellExit(2.0, 1.0, GRIPPED)])
    assert not answer.accepted and answer.reason == "bad_dwell_exit"


def test_a_pending_switch_inside_the_window_caps_the_jump():
    """A trajectory handed over to start inside the skipped span would start mid-way: the jump stops at its switch time."""
    jtc = running([DwellExit(1.0, 2.0, GRIPPED)])
    while jtc.clock_s < 1.1 - DT / 2:
        jtc.tick(at([0.5, 0.2]), DT)
    hold = JointTrajectory(t=np.array([0.0, 0.5]), joint_names=JOINTS,
                           positions=np.array([[0.5, 0.2], [0.5, 0.2]]))
    assert jtc.submit(hold, at_s=1.6, name="next").accepted
    jtc.tick(at([0.5, 0.2]), DT, signals={"gripper_closed_for_s": 1.0})
    assert jtc.active_name in ("pick", "next")
    assert jtc.active_name == "next" or jtc.clock_s <= 1.6 + 1e-9
