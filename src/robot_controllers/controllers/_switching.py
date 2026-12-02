"""What a switch from one trajectory to the next shares: the state a trajectory commands at a time (its end
held at rest), its acceleration there, the continuity check on a new trajectory's start, the overshoot a tick
carries past a switch time, and the cross-fade of an opt-in blend.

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


def smoothstep(s: float) -> tuple[float, float, float]:
    """The C2 smoothstep weight w(s) = 10 s^3 - 15 s^4 + 6 s^5 for s in [0, 1], with dw/ds and d2w/ds2.

    WHY this weight: w, dw/ds and d2w/ds2 are all 0 at s = 0, and at s = 1 w is 1 with both derivatives 0,
    so a cross-fade begins and ends without a step in position, velocity or acceleration.
    """
    weight = s * s * s * (10.0 + s * (6.0 * s - 15.0))
    slope = 30.0 * s * s * (1.0 - s) * (1.0 - s)
    curvature = 60.0 * s * (1.0 - s) * (1.0 - 2.0 * s)
    return weight, slope, curvature


@dataclass(frozen=True, slots=True)
class Fade:
    """A blended switch still in progress: what was commanded before it, cross-faded out over `duration_s`.

    The old side is `sampler` running on from `switch_s` on its own clock (holding its end at rest), and
    `under` when that trajectory was itself still fading in. WHY the whole old command and not the old
    trajectory alone: a second switch during a fade must start from what was actually being commanded, or
    the position steps.
    """

    sampler: TrajectorySampler
    under: Fade | None
    switch_s: float
    duration_s: float

    def mix(
        self, tau: float, position: np.ndarray, velocity: np.ndarray, effort: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The command `tau` s after the switch, from the new trajectory's own sample there:

            q = (1 - w) q_old + w q_new
            v = (1 - w) v_old + w v_new + dw/dtau (q_new - q_old)

        WHY the last term: the velocity command is the time derivative of the position command, so the
        board's damping does not fight the fade. Effort (the feed-forward) is faded as the position is.
        """
        old_position, old_velocity, old_effort = commanded_at(self.sampler, self.under, self.switch_s + tau)
        weight, slope, _ = smoothstep(tau / self.duration_s)
        keep = 1.0 - weight
        return (
            keep * old_position + weight * position,
            keep * old_velocity + weight * velocity + (slope / self.duration_s) * (position - old_position),
            keep * old_effort + weight * effort,
        )

    def still_running_at(self, time: float) -> Fade | None:
        """This fade as seen from `time` after its switch on: itself while it runs, without the fades under
        it that have finished by then, and None once it is over. Time only moves on, so a finished fade
        never contributes again; dropping it keeps a long run of blended switches from holding every old
        trajectory."""
        if time >= self.duration_s:
            return None
        under = None if self.under is None else self.under.still_running_at(self.switch_s + time)
        return self if under is self.under else Fade(self.sampler, under, self.switch_s, self.duration_s)


def commanded_at(
    sampler: TrajectorySampler, fade: Fade | None, time: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(position, velocity, effort) commanded at `time` on a trajectory that was switched to through `fade`
    (None: an exact switch, or none at all): its end held at rest, a fade still in progress mixed in."""
    position, velocity, effort = sample_held(sampler, time)
    if fade is not None and time < fade.duration_s:
        return fade.mix(time, position, velocity, effort)
    return position, velocity, effort


def acceleration_commanded_at(sampler: TrajectorySampler, fade: Fade | None, time: float) -> np.ndarray:
    """The time derivative of `commanded_at`'s velocity: the trajectory's own acceleration, and inside a fade

        a = (1 - w) a_old + w a_new + 2 dw/dtau (v_new - v_old) + d2w/dtau2 (q_new - q_old).
    """
    acceleration = acceleration_at(sampler, time)
    if fade is None or time >= fade.duration_s:
        return acceleration
    position, velocity, _ = sample_held(sampler, time)
    old_time = fade.switch_s + time
    old_position, old_velocity, _ = commanded_at(fade.sampler, fade.under, old_time)
    old_acceleration = acceleration_commanded_at(fade.sampler, fade.under, old_time)
    weight, slope, curvature = smoothstep(time / fade.duration_s)
    return (
        (1.0 - weight) * old_acceleration
        + weight * acceleration
        + 2.0 * (slope / fade.duration_s) * (velocity - old_velocity)
        + (curvature / fade.duration_s**2) * (position - old_position)
    )
