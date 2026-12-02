"""Acceptance J9: the continuity check, predicted_state and the overshoot carry have ONE implementation, shared by
JointTrajectoryController.submit and BranchingJointTrajectoryController.splice; the branching controller keeps
passing its own tests unmodified (tests/test_branching_jtc.py is the rest of J9).

Observable form: the two controllers agree bit-for-bit wherever their features overlap (refusal at the same
tolerance boundary, the same prediction, the same commands across a time-exact switch), and only one source file
under controllers/ compares a start against a continuity tolerance.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from robot_controllers.controllers import BranchingJointTrajectoryController, SpliceError
from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

from test_acceptance_submit_common import cruise, measured, pva, trajectory_from

TOL_RAD, TOL_RAD_S = 2e-3, 2e-2
CONTROLLERS_DIR = Path(__file__).resolve().parents[1] / "src" / "robot_controllers" / "controllers"


def pair(trajectory):
    plain = JointTrajectoryController(
        trajectory, JointTrajectoryConfig(continuity_tol_rad=TOL_RAD, continuity_tol_rad_s=TOL_RAD_S)
    )
    branching = BranchingJointTrajectoryController(
        trajectory, continuity_tol_rad=TOL_RAD, continuity_tol_rad_s=TOL_RAD_S
    )
    return plain, branching


def curved():
    return trajectory_from(lambda t: ((0.1 + 0.4 * t * t, 0.2 - 0.1 * t), (0.8 * t, -0.1)), 1.5)


@pytest.mark.parametrize("offset", [0.0, 1.0e-3, 1.999e-3, 2.0e-3, 2.001e-3, 5e-3, -2.001e-3])
@pytest.mark.parametrize("speed_offset", [0.0, 1.99e-2, 2.01e-2])
def test_submit_and_splice_refuse_at_the_same_boundary(offset, speed_offset):
    """J9: the same start offset is refused by submit iff splice raises, at the same tolerance."""
    plain, branching = pair(curved())
    for controller in (plain, branching):
        for _ in range(20):
            controller.tick(measured(), 0.01)
    at_s = 0.7
    position, velocity, _ = pva(plain.predicted_state(at_s))
    start = position + np.array([offset, 0.0])
    speed = velocity + np.array([speed_offset, 0.0])
    candidate = trajectory_from(lambda t: (tuple(start + speed * t), tuple(speed)), 0.5)
    accepted = plain.submit(candidate, at_s=at_s, name="c").accepted
    try:
        branching.splice(candidate, at_s=at_s, name="c")
        spliced = True
    except SpliceError:
        spliced = False
    assert accepted == spliced


@pytest.mark.parametrize("at_s", [0.0, 0.013, 0.5, 1.2345, 1.5, 4.0])
def test_predicted_state_matches_the_branching_prediction_bit_for_bit(at_s):
    """J9: one prediction: plain predicted_state (position, velocity, acceleration) equals branching's
    predicted_state + predicted_accel exactly."""
    plain, branching = pair(curved())
    position, velocity, acceleration = pva(plain.predicted_state(at_s))
    theirs = branching.predicted_state(at_s)
    np.testing.assert_array_equal(position, theirs.position)
    np.testing.assert_array_equal(velocity, theirs.velocity)
    np.testing.assert_array_equal(acceleration, branching.predicted_accel(at_s))


def test_a_timed_submit_commands_what_a_splice_commands_tick_for_tick():
    """J9: the overshoot carry is one implementation: submit(at_s) and splice(at_s) give bit-identical commands
    across jittered dts, a stall over the switch included."""
    first = curved()
    plain, branching = pair(first)
    dts = [0.01, 0.013, 0.004, 0.027, 0.0, 0.009, 0.061] * 40
    for dt in dts[:30]:
        plain.tick(measured(), dt)
        branching.tick(measured(), dt)
    at_s = 0.6789
    position, velocity, _ = pva(plain.predicted_state(at_s))
    second = trajectory_from(lambda t: (tuple(position + velocity * t), tuple(velocity)), 1.0)
    assert plain.submit(second, at_s=at_s, name="next").accepted
    branching.splice(second, at_s=at_s, name="next")
    for dt in dts[30:]:
        ours, _ = plain.tick(measured(), dt)
        theirs, _ = branching.tick(measured(), dt)
        np.testing.assert_array_equal(ours.position, theirs.position)
        np.testing.assert_array_equal(ours.velocity, theirs.velocity)
        assert plain.clock_s == branching.clock_s


def test_only_one_source_file_compares_a_start_against_a_continuity_tolerance():
    """J9: ONE implementation of the continuity check: exactly one module under controllers/ holds a comparison
    involving a continuity tolerance (a copy in joint_trajectory.py beside branching_jtc.py's fails this)."""
    holders = []
    for path in sorted(CONTROLLERS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and "tol" in ast.unparse(node) and "continuity" in ast.unparse(node):
                holders.append(path.name)
                break
    assert len(holders) <= 1, f"continuity compared in {holders}: factor it into one shared helper"


def test_branching_stays_a_plain_branching_controller():
    """J9: the branching controller keeps its own API (splice raises SpliceError, predicted_state a JointState)."""
    branching = BranchingJointTrajectoryController(cruise(), continuity_tol_rad=TOL_RAD, continuity_tol_rad_s=TOL_RAD_S)
    assert type(branching.predicted_state(0.5)).__name__ == "JointState"
    with pytest.raises(SpliceError):
        branching.splice(cruise(start=1.0), at_s=0.5, name="far")
