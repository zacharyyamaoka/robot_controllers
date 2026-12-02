"""Unit tests of the Cartesian admittance (force) controller (pure numpy, no MuJoCo; CONTRACT amendment 7)."""

from __future__ import annotations

import numpy as np
import pytest
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import PoseTrajectory

from robot_controllers import controller
from robot_controllers.controllers.cartesian_admittance import (
    AdmittanceSetpoint,
    CartesianAdmittanceConfig,
    CartesianAdmittanceController,
)

NAMES = ("x", "y", "z")
DOWN = np.diag([1.0, -1.0, -1.0])


def _arm():
    """A Cartesian 3-DOF 'arm' (prismatic x, y, z), tool pointing down."""
    def kinematics(q):
        jac = np.zeros((6, 3))
        jac[:3, :3] = np.eye(3)
        return np.asarray(q, float).copy(), DOWN, jac

    return kinematics


def _path(duration=2.0):
    t = np.linspace(0.0, duration, 51)
    positions = np.array([0.0, 0.0, 0.05]) + (t / duration)[:, None] * np.array([0.2, 0.0, 0.0])
    return PoseTrajectory(t=t, positions=positions, orientations=np.tile([1.0, 0.0, 0.0, 0.0], (51, 1)))


def _run(ctrl, wall, steps, setpoint=None, k_env=40000.0):
    """An ideal position-tracking arm against a spring surface: force = k_env * penetration along `wall`'s normal."""
    normal, offset = wall
    q = np.array([0.0, 0.0, 0.05])
    forces = []
    for _ in range(steps):
        pen = offset - float(normal @ q)
        force = k_env * max(0.0, pen)
        # the F/T reads the environment's push in the tool frame (tool frame = DOWN)
        ctrl.observe_wrench(np.concatenate([DOWN.T @ (normal * force), np.zeros(3)]))
        state = JointState(name=NAMES, position=q)
        command, _ = ctrl.tick(state, 0.002) if setpoint is None else ctrl.command(state, 0.002, setpoint(q))
        q = np.asarray(command.position, float)
        forces.append(force)
    return np.array(forces), q


def test_it_holds_the_set_force_along_the_axis_while_the_path_slides_it():
    cfg = CartesianAdmittanceConfig(kinematics=_arm(), force_axis=(0.0, 0.0, 1.0), force_n=10.0)
    ctrl = CartesianAdmittanceController(_path(), cfg, joint_names=NAMES)
    forces, q = _run(ctrl, (np.array([0.0, 0.0, 1.0]), 0.0), 4000)  # 50 mm in at 10 N / 800 = 12.5 mm/s first
    assert abs(forces[-300:].mean() - 10.0) < 0.3
    assert q[0] == pytest.approx(0.2, abs=1e-3)  # position along the path


def test_the_axis_can_be_any_direction_a_wall():
    # a wall facing -x at x = 0.1: force along -x out of it, the tool slides along y
    n = np.array([-1.0, 0.0, 0.0])
    ctrl = CartesianAdmittanceController(None, CartesianAdmittanceConfig(kinematics=_arm()), joint_names=NAMES)
    target = lambda q: AdmittanceSetpoint(np.array([0.0, 0.1, 0.05]), np.zeros(3), DOWN, axis=n, force_n=8.0)  # noqa: E731
    forces, q = _run(ctrl, (n, -0.1), 6000, setpoint=target)
    assert abs(forces[-300:].mean() - 8.0) < 0.3 and q[1] == pytest.approx(0.1, abs=1e-3)


def test_the_floor_bounds_the_axis_and_no_axis_is_pure_position():
    ctrl = CartesianAdmittanceController(None, CartesianAdmittanceConfig(kinematics=_arm()), joint_names=NAMES)
    up = np.array([0.0, 0.0, 1.0])
    _, q = _run(ctrl, (up, -1.0), 2000, setpoint=lambda q: AdmittanceSetpoint(
        np.zeros(3), np.zeros(3), DOWN, axis=up, force_n=10.0, floor_m=0.03))
    assert q[2] == pytest.approx(0.03, abs=1e-6)  # nothing to press on: it stops at the floor
    _, q = _run(ctrl, (up, -1.0), 500, setpoint=lambda q: AdmittanceSetpoint(
        np.array([0.05, 0.0, 0.07]), np.zeros(3), DOWN))
    np.testing.assert_allclose(q, [0.05, 0.0, 0.07], atol=1e-6)


def test_over_the_force_limit_it_reports_aborted():
    cfg = CartesianAdmittanceConfig(kinematics=_arm(), force_axis=(0.0, 0.0, 1.0), force_n=10.0, max_force_n=12.0)
    ctrl = CartesianAdmittanceController(_path(), cfg, joint_names=NAMES)
    _run(ctrl, (np.array([0.0, 0.0, 1.0]), 0.0), 3000, k_env=4e6)
    assert ctrl.status == "aborted"


def test_config_is_validated_and_the_registry_builds_it():
    with pytest.raises(ValueError):
        CartesianAdmittanceConfig(kinematics=_arm(), force_axis=(0.0, 0.0, 1.0), force_n=10.0, max_force_n=5.0)
    with pytest.raises(ValueError):
        CartesianAdmittanceController(_path(), CartesianAdmittanceConfig())
    built = controller("force_admittance_controller").build(_path(), config=CartesianAdmittanceConfig(kinematics=_arm()))
    assert isinstance(built, CartesianAdmittanceController) and built.status == "running"
