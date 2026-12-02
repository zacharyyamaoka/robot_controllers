"""What a switch from one trajectory to the next shares: the state a trajectory commands at a time (its end
held at rest), its acceleration there, the continuity check on a new trajectory's start, and the overshoot a
tick carries past a switch time.

WHY one module (CONTRACT amendment 8): `JointTrajectoryController.submit` and
`BranchingJointTrajectoryController.splice` both switch at a time on the active clock that was given ahead.
With one implementation the two cannot drift apart: tests/test_acceptance_submit_shared_helpers.py holds
them to the same refusals, the same predictions and bit-identical commands across a switch.

Every `time` here is on the trajectory's own `t` axis, as `TrajectorySampler.sample` takes it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from robot_controllers.controllers._sampling import END_TOLERANCE_S, TrajectorySampler

CROSSING_TOLERANCE_S = END_TOLERANCE_S
"""A switch time this close ahead of the clock counts as crossed (summed dts carry float round-off)."""


def overshoot_s(clock_s: float, at_s: float) -> float | None:
    """How far the clock is past `at_s` (>= 0 s), or None while `at_s` is still ahead of it.

    WHY the switch carries it: a tick that crosses `at_s` by 4 ms runs the new trajectory 4 ms in, so the
    schedule never slips and deciding a tick early or late costs no timing error (ros2_control's JTC counts
    a new trajectory's time_from_start from its start time, not from the update that adopts it).
    """
    if at_s > clock_s + CROSSING_TOLERANCE_S:
        return None
    return max(clock_s - at_s, 0.0)


def sample_held(sampler: TrajectorySampler, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(position, velocity, effort) a controller commands at `time`: the trajectory's sample there, at rest
    from its end on (the hold)."""
    position, velocity, effort = sampler.sample(time)
    if time + END_TOLERANCE_S >= sampler.end_time:
        velocity = np.zeros_like(position)  # the hold after the end is at rest, as the JTC commands it
    return position, velocity, effort


def acceleration_at(sampler: TrajectorySampler, time: float) -> np.ndarray:
    """The trajectory's acceleration at `time`: its accelerations if it has them, else the slope of its
    velocities (zero for positions alone, which are piecewise linear), zero before its start and from its
    end on."""
    trajectory = sampler.trajectory
    count = len(trajectory)
    if count < 2 or time + END_TOLERANCE_S >= sampler.end_time or time < sampler.start_time:
        return np.zeros(trajectory.n_joints)
    times = trajectory.t
    lower = int(np.searchsorted(times, time, side="right")) - 1
    lower = min(max(lower, 0), count - 2)
    if trajectory.accelerations is not None:
        weight = (time - times[lower]) / (times[lower + 1] - times[lower])
        accelerations = trajectory.accelerations
        return (1.0 - weight) * accelerations[lower] + weight * accelerations[lower + 1]
    if trajectory.velocities is not None:
        span = times[lower + 1] - times[lower]
        return (trajectory.velocities[lower + 1] - trajectory.velocities[lower]) / span
    return np.zeros(trajectory.n_joints)


@dataclass(frozen=True)
class StartMismatch:
    """Where a new trajectory's start is off the state it has to join, beyond the tolerance."""

    quantity: Literal["position", "velocity"]
    joint: str
    error: float  # rad or rad/s
    tolerance: float

    def off(self, reference: str) -> str:
        """In words, e.g. "starts 0.005 rad off the predicted position of shoulder (tolerance 0.002 rad)"."""
        unit = "rad" if self.quantity == "position" else "rad/s"
        return (
            f"starts {self.error:.4g} {unit} off the {reference} {self.quantity} of {self.joint} "
            f"(tolerance {self.tolerance:g} {unit})"
        )


def start_mismatch(
    joint_names: Sequence[str],
    position: np.ndarray,
    velocity: np.ndarray | None,
    expected_position: np.ndarray,
    expected_velocity: np.ndarray | None,
    *,
    tol_rad: float | np.ndarray | None,
    tol_rad_s: float | np.ndarray | None,
) -> StartMismatch | None:
    """The check on a new trajectory's start: None when (`position`, `velocity`) joins (`expected_position`,
    `expected_velocity`) with every joint's error <= its tolerance, else the joint furthest off, position
    before velocity. A tolerance is one value or one per joint; None switches that check off. A NaN counts
    as off."""
    for quantity, start, expected, tolerance in (
        ("position", position, expected_position, tol_rad),
        ("velocity", velocity, expected_velocity, tol_rad_s),
    ):
        if tolerance is None:
            continue
        error = np.abs(start - expected)
        off = ~(error <= tolerance)
        if off.any():
            worst = int(np.argmax(np.where(off, np.nan_to_num(error, nan=np.inf), -1.0)))
            limit = float(np.broadcast_to(tolerance, error.shape)[worst])
            return StartMismatch(quantity, joint_names[worst], float(error[worst]), limit)
    return None
