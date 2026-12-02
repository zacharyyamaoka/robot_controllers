"""Shared builders for the JTC contract v2 acceptance tests (tests/test_acceptance_submit_*.py).

Written by the acceptance author BEFORE the implementation and read-only to the builder: a builder that cannot pass
a test reports FAIL; it never edits these files. Choices for details the contract leaves open are in
tests/test_acceptance_submit_README.md.

Zach, 2026-12-02: "JTC just blends between Trajectories"; "send trajectories that will kick in at future points";
"turn on a checker so it will reject if too far away".

This module holds no tests; it is named test_acceptance_submit_* only so the whole ruler shares one prefix.
"""

from __future__ import annotations

import numpy as np
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

JOINTS = ("shoulder", "elbow")
PERIOD_S = 0.01
STOCK_DOC = "https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html"
REASONS = {
    "in_the_past",
    "discontinuous_position",
    "discontinuous_velocity",
    "start_far_from_measured",
    "aborted",
    "bad_trajectory",
}
EVENT_KINDS = {"activated", "replaced", "refused", "done", "aborted"}


def trajectory_from(motion, duration_s: float, step_s: float = PERIOD_S, joints=JOINTS) -> JointTrajectory:
    """Sample `motion(t) -> (positions, velocities)` on [0, duration_s]."""
    times = np.round(np.arange(0.0, duration_s + step_s / 2, step_s), 12)
    positions, velocities = zip(*(motion(float(t)) for t in times), strict=True)
    return JointTrajectory(
        t=times, joint_names=joints, positions=np.array(positions), velocities=np.array(velocities)
    )


def cruise(speed: float = 0.5, start: float = 0.0, duration_s: float = 2.0, elbow: float = 0.2) -> JointTrajectory:
    """Shoulder at constant speed from `start`, elbow still at `elbow`."""
    return trajectory_from(lambda t: ((start + speed * t, elbow), (speed, 0.0)), duration_s)


def oracle(trajectory: JointTrajectory, time_s: float) -> tuple[np.ndarray, np.ndarray]:
    """robot_msgs' own sampler (independent of the controller's): position and velocity at `time_s`, ends held."""
    state = trajectory.joint_state_at(float(time_s), extrapolate="clamp")
    return np.asarray(state.position, dtype=float), np.asarray(state.velocity, dtype=float)


def measured(position=(0.0, 0.2)) -> JointState:
    return JointState(name=JOINTS, position=np.array(position, dtype=float), velocity=np.zeros(2))


def jtc(trajectory: JointTrajectory | None = None, **config) -> JointTrajectoryController:
    trajectory = cruise() if trajectory is None else trajectory
    return JointTrajectoryController(trajectory, JointTrajectoryConfig(**config) if config else None)


def tick(controller, dt: float = PERIOD_S, state: JointState | None = None):
    command, _ = controller.tick(measured() if state is None else state, dt)
    return command


def run(controller, ticks: int, dt: float = PERIOD_S, state: JointState | None = None):
    return [tick(controller, dt, state) for _ in range(ticks)]


def pva(predicted) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """predicted_state's answer as (positions, velocities, accelerations): a 3-tuple, or an object with
    position / velocity / acceleration attributes (either form is accepted, see the README table)."""
    if hasattr(predicted, "acceleration"):
        return (
            np.asarray(predicted.position, dtype=float),
            np.asarray(predicted.velocity, dtype=float),
            np.asarray(predicted.acceleration, dtype=float),
        )
    positions, velocities, accelerations = predicted
    return (
        np.asarray(positions, dtype=float),
        np.asarray(velocities, dtype=float),
        np.asarray(accelerations, dtype=float),
    )


def kinds(events) -> list[tuple[str, str]]:
    return [(event.kind, event.name) for event in events]
