"""Acceptance 9.2 (parity gate): with no columns, `compliant_trajectory_controller` IS the JTC — every ServoCommand
equal field for field, tick for tick, through replace_input, submit, a blend, a refusal, the end hold and an abort.
Plus where it is registered. Ruler, written 2026-12-02 before the build; read-only to the builder."""

from __future__ import annotations

import numpy as np
import pytest

from robot_controllers import controller
from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController
from robot_controllers.registry import JOINT_TRAJECTORY

from test_acceptance_compliant_common import (
    columns_for,
    compliant_type,
    jittered,
    measured,
    same_command,
    wavy,
)


def compliant_controller(message, config=None):
    from robot_controllers.controllers.compliant_trajectory import CompliantTrajectoryController

    return CompliantTrajectoryController(message, config)


def wrap(trajectory, plain: bool):
    return compliant_type().plain(trajectory) if plain else trajectory


def assert_twins(jtc, twin, where: str) -> None:
    assert twin.status == jtc.status, where
    assert twin.clock_s == jtc.clock_s, where
    assert twin.pending == jtc.pending, where
    assert twin.active_name == jtc.active_name, where
    assert twin.time_remaining_s == jtc.time_remaining_s, where
    for at in (jtc.clock_s, jtc.clock_s + 0.05, jtc.clock_s + 0.4):
        for a, b in zip(jtc.predicted_state(at), twin.predicted_state(at), strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=where)
    assert [(e.kind, e.name, e.clock_s, e.reason) for e in twin.drain_events()] == [
        (e.kind, e.name, e.clock_s, e.reason) for e in jtc.drain_events()
    ], where


def drive(jtc, twin, ticks: int, *, start: int = 0, state=None) -> None:
    state = measured() if state is None else state
    for k in range(start, start + ticks):
        dt = jittered(k)
        command_j, _ = jtc.tick(state, dt)
        command_c, _ = twin.tick(state, dt)
        assert same_command(command_c, command_j), f"tick {k}: {command_c!r} != {command_j!r}"
        assert command_c.stiffness is None and command_c.damping is None, f"tick {k}"
        assert_twins(jtc, twin, f"tick {k}")


CONFIGS = [
    JointTrajectoryConfig(),
    JointTrajectoryConfig(max_effort_nm=(4.0, 3.0, 0.9)),
    JointTrajectoryConfig(blend_s=0.15, continuity_tol_rad=0.5, continuity_tol_rad_s=5.0),
    JointTrajectoryConfig(start_tolerance_rad=0.3, max_effort_nm=2.5),
]


@pytest.mark.parametrize("plain", [False, True], ids=["JointTrajectory", "CompliantJointTrajectory.plain"])
@pytest.mark.parametrize("config", CONFIGS, ids=["default", "capped", "blended_checked", "start_checked"])
def test_with_no_columns_every_command_and_status_equals_the_jtc(plain, config):
    first, second, third = wavy(), wavy(0.8, 0.011, phase=0.4), wavy(1.0, 0.005, phase=-0.3)
    jtc = JointTrajectoryController(first, config)
    twin = compliant_controller(wrap(first, plain), config)
    drive(jtc, twin, 25)
    # a timed submit, then a replacement of it, then a refused one (in the past)
    at = jtc.clock_s + 0.1
    for name, message in (("second", second), ("third", third)):
        got_j = jtc.submit(message, at_s=at, name=name)
        got_c = twin.submit(wrap(message, plain), at_s=at, name=name)
        assert got_c == got_j
    assert twin.submit(wrap(second, plain), at_s=-1.0, name="late") == jtc.submit(second, at_s=-1.0, name="late")
    drive(jtc, twin, 40, start=25)
    # a next-tick submit, and a replace_input
    assert twin.submit(wrap(second, plain), name="next") == jtc.submit(second, name="next")
    drive(jtc, twin, 10, start=65)
    jtc.replace_input(first)
    twin.replace_input(wrap(first, plain))
    drive(jtc, twin, 120, start=75)  # runs past the end: the hold at rest, status done
    assert jtc.status == "done"


@pytest.mark.parametrize("plain", [False, True], ids=["JointTrajectory", "CompliantJointTrajectory.plain"])
def test_a_path_tolerance_abort_and_its_hold_are_the_jtcs(plain):
    config = JointTrajectoryConfig(path_tolerance_rad=0.2, max_effort_nm=(5.0, 5.0, 1.0))
    jtc = JointTrajectoryController(wavy(), config)
    twin = compliant_controller(wrap(wavy(), plain), config)
    drive(jtc, twin, 5)
    far = measured(position=(1.5, -0.2, 0.4))  # shoulder 1.4 rad off: aborts
    drive(jtc, twin, 6, start=5, state=far)
    assert jtc.status == "aborted"
    # after an abort a timed submit is refused, a next-tick one taken
    assert twin.submit(wrap(wavy(), plain), at_s=1.0) == jtc.submit(wavy(), at_s=1.0)
    assert twin.submit(wrap(wavy(), plain)) == jtc.submit(wavy())
    drive(jtc, twin, 10, start=11)


@pytest.mark.parametrize("plain", [False, True], ids=["JointTrajectory", "CompliantJointTrajectory.plain"])
def test_refusals_are_the_jtcs(plain):
    jtc = JointTrajectoryController(wavy(), JointTrajectoryConfig(continuity_tol_rad=0.01))
    twin = compliant_controller(wrap(wavy(), plain), JointTrajectoryConfig(continuity_tol_rad=0.01))
    drive(jtc, twin, 3)
    other_joints = wavy(joints=("a", "b", "c"))
    jumped = wavy(phase=2.0)
    for message in (other_joints, jumped):
        assert twin.submit(wrap(message, plain), at_s=0.5, name="x") == jtc.submit(message, at_s=0.5, name="x")
    assert twin.submit(None, at_s=0.5) == jtc.submit(None, at_s=0.5)
    drive(jtc, twin, 5, start=3)


def test_with_columns_position_velocity_and_feedforward_are_still_the_jtcs_on_nominal():
    trajectory = wavy()
    message = compliant_type()(trajectory=trajectory, **columns_for(trajectory, nan_cell=True))
    jtc = JointTrajectoryController(trajectory)
    twin = compliant_controller(message)
    for k in range(90):
        dt = jittered(k)
        command_j, _ = jtc.tick(measured(), dt)
        command_c, _ = twin.tick(measured(), dt)
        np.testing.assert_array_equal(command_c.position, command_j.position)
        np.testing.assert_array_equal(command_c.velocity, command_j.velocity)
        np.testing.assert_array_equal(command_c.feedforward_effort, command_j.feedforward_effort)
        assert command_c.name == command_j.name
        assert command_c.stiffness is not None  # the columns are there: this is not the plain stream
    assert twin.status == jtc.status == "done"


def test_it_is_registered_in_the_joint_trajectory_box_as_a_variant_of_the_jtc():
    spec = controller("compliant_trajectory_controller")
    assert spec.box == JOINT_TRAJECTORY
    assert spec.maturity == "built" and spec.runs_on == "board"
    assert spec.variant_of == "joint_trajectory_controller"
    assert spec.config_class() is JointTrajectoryConfig
    from robot_controllers.controllers.compliant_trajectory import CompliantTrajectoryController

    assert spec.controller_class() is CompliantTrajectoryController
    built = spec.build(wavy())
    assert isinstance(built, CompliantTrajectoryController)
    built_compliant = spec.build(compliant_type().plain(wavy()))
    command, _ = built_compliant.tick(measured(), 0.02)
    assert command.stiffness is None
