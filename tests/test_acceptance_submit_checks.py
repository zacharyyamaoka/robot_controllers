"""Acceptance J3: the submit checks, each switched by a config field whose None means off.

- continuity_tol_rad / continuity_tol_rad_s: the new trajectory's first sample against predicted_state(at_s)
  (ros2's JTC bridges from the old trajectory at the handoff instant for "velocity continuity and no position
  jumps"; here the planner plans from that state and the controller only checks it, as branching_jtc's splice).
- start_tolerance_rad: the new trajectory's first sample against the measured state passed as measured= (for a
  start from rest). Stock prior art: MoveIt's trajectory execution `allowed_start_tolerance`.

Stock semantics checked: https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html
Zach, 2026-12-02: "turn on a checker so it will reject if too far away".
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig

from test_acceptance_submit_common import cruise, jtc, measured, run, tick


def test_the_three_check_fields_exist_and_default_to_off():
    """J3: JointTrajectoryConfig has continuity_tol_rad, continuity_tol_rad_s and start_tolerance_rad, all None by
    default (off)."""
    fields = {f.name: f.default for f in dataclasses.fields(JointTrajectoryConfig)}
    assert fields.get("continuity_tol_rad", "missing") is None
    assert fields.get("continuity_tol_rad_s", "missing") is None
    assert fields.get("start_tolerance_rad", "missing") is None


def test_with_checks_off_a_discontinuous_submit_is_accepted():
    """J3: None means off: a 0.3 rad jump and a 0.5 rad/s step are accepted (the caller owns continuity, as
    replace_input today)."""
    controller = jtc()
    run(controller, 10)
    result = controller.submit(cruise(speed=0.0, start=0.55), at_s=0.5, name="jump", measured=measured((1.0, 1.0)))
    assert result.accepted is True


def test_a_position_jump_beyond_tolerance_is_refused_discontinuous_position():
    """J3: |new.q(0) - predicted.q(at_s)| > continuity_tol_rad on any joint -> reason discontinuous_position."""
    controller = jtc(continuity_tol_rad=2e-3, continuity_tol_rad_s=2e-2)
    run(controller, 10)
    result = controller.submit(cruise(start=0.25 + 5e-3), at_s=0.5, name="off")
    assert result.accepted is False
    assert result.reason == "discontinuous_position"
    assert "shoulder" in result.detail
    assert controller.pending is None


def test_a_position_within_tolerance_is_accepted():
    """J3: an offset inside continuity_tol_rad is accepted."""
    controller = jtc(continuity_tol_rad=2e-3, continuity_tol_rad_s=2e-2)
    run(controller, 10)
    assert controller.submit(cruise(start=0.25 + 1e-3), at_s=0.5, name="near").accepted


def test_a_velocity_step_beyond_tolerance_is_refused_discontinuous_velocity():
    """J3: same position, |new.v(0) - predicted.v(at_s)| > continuity_tol_rad_s -> discontinuous_velocity."""
    controller = jtc(continuity_tol_rad=2e-3, continuity_tol_rad_s=2e-2)
    run(controller, 10)
    result = controller.submit(cruise(speed=0.0, start=0.25), at_s=0.5, name="stop_dead")
    assert result.accepted is False
    assert result.reason == "discontinuous_velocity"


def test_the_velocity_check_alone_can_be_on():
    """J3: each check has its own switch: velocity on, position off -> a position jump at matching speed passes."""
    controller = jtc(continuity_tol_rad_s=2e-2)
    run(controller, 10)
    assert controller.submit(cruise(start=0.9), at_s=0.5, name="jump_same_speed").accepted
    refused = controller.submit(cruise(speed=0.0, start=0.25), at_s=0.5, name="stop_dead")
    assert refused.reason == "discontinuous_velocity"


def test_continuity_is_against_the_predicted_hold_past_the_end():
    """J3/J4: past the active end the prediction is the held end sample at rest, so a start there at rest passes
    and one still moving is refused."""
    controller = jtc(cruise(duration_s=1.0), continuity_tol_rad=2e-3, continuity_tol_rad_s=2e-2)
    tick(controller)
    assert controller.submit(cruise(speed=0.0, start=0.5), at_s=1.5, name="rest").accepted
    refused = controller.submit(cruise(speed=0.5, start=0.5), at_s=1.5, name="moving")
    assert refused.reason == "discontinuous_velocity"


def test_per_joint_tolerances_follow_the_joint_order():
    """J3: a tuple tolerance is one value per joint in the trajectory's joint order."""
    controller = jtc(continuity_tol_rad=(1e-3, 0.1))
    run(controller, 10)
    assert controller.submit(cruise(start=0.25, elbow=0.25), at_s=0.5, name="elbow_loose").accepted
    refused = controller.submit(cruise(start=0.255), at_s=0.5, name="shoulder_tight")
    assert refused.reason == "discontinuous_position"


def test_start_far_from_measured_is_refused_when_the_check_is_on():
    """J3: start_tolerance_rad set and |new.q(0) - measured.q| beyond it -> start_far_from_measured."""
    controller = jtc(cruise(speed=0.0, duration_s=0.2), start_tolerance_rad=0.01)
    run(controller, 30)  # done, holding (0, 0.2)
    result = controller.submit(cruise(start=0.0), name="go", measured=measured((0.05, 0.2)))
    assert result.accepted is False
    assert result.reason == "start_far_from_measured"
    assert controller.pending is None


def test_start_near_measured_is_accepted():
    """J3: a start within start_tolerance_rad of the measured state is accepted."""
    controller = jtc(cruise(speed=0.0, duration_s=0.2), start_tolerance_rad=0.01)
    run(controller, 30)
    assert controller.submit(cruise(start=0.0), name="go", measured=measured((0.005, 0.2))).accepted


def test_start_tolerance_off_ignores_measured():
    """J3: start_tolerance_rad None (off): measured= is not consulted."""
    controller = jtc(cruise(speed=0.0, duration_s=0.2))
    run(controller, 30)
    assert controller.submit(cruise(start=0.0), name="go", measured=measured((3.0, -3.0))).accepted


def test_the_measured_state_is_selected_by_joint_name():
    """J3: measured may carry more joints in any order (CONTRACT §2); the check reads the controller's joints by
    name."""
    from robot_msgs.sensor import JointState

    controller = jtc(cruise(speed=0.0, duration_s=0.2), start_tolerance_rad=0.01)
    run(controller, 30)
    state = JointState(name=("claw", "elbow", "shoulder"), position=np.array([9.0, 0.2, 0.0]))
    assert controller.submit(cruise(start=0.0), name="go", measured=state).accepted
    far = JointState(name=("claw", "elbow", "shoulder"), position=np.array([0.0, 0.2, 0.5]))
    assert controller.submit(cruise(start=0.0), name="go", measured=far).reason == "start_far_from_measured"


@pytest.mark.parametrize("field", ["continuity_tol_rad", "continuity_tol_rad_s", "start_tolerance_rad"])
def test_negative_tolerances_are_refused_at_config_time(field):
    """J3: tolerance fields validate like the existing per-joint fields (finite, >= 0)."""
    with pytest.raises(ValueError):
        JointTrajectoryConfig(**{field: -1.0})
