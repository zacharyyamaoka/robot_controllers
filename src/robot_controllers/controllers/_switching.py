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
from dataclasses import dataclass, replace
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


MAX_FADES = 4
"""The most cross-fades that run at once, however often a blended switch comes (see `fade_from`). Up to this
many overlapping fades are mixed exactly."""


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
    shift: tuple[np.ndarray, np.ndarray] | None = None
    """A constant (position, effort) added to the old side, set by `fade_from` when it lets a fade go."""

    def old(self, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The old side `tau` s after the switch: what was being commanded, running on."""
        position, velocity, effort = commanded_at(self.sampler, self.under, self.switch_s + tau)
        if self.shift is not None:
            position, effort = position + self.shift[0], effort + self.shift[1]
        return position, velocity, effort

    def mix(
        self, tau: float, position: np.ndarray, velocity: np.ndarray, effort: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The command `tau` s after the switch, from the new trajectory's own sample there:

            q = (1 - w) q_old + w q_new
            v = (1 - w) v_old + w v_new + dw/dtau (q_new - q_old)

        WHY the last term: the velocity command is the time derivative of the position command, so the
        board's damping does not fight the fade. Effort (the feed-forward) is faded as the position is.
        """
        old_position, old_velocity, old_effort = self.old(tau)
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
        return self if under is self.under else replace(self, under=under)

    @property
    def depth(self) -> int:
        """How many cross-fades are running here: this one and every one under it."""
        count, fade = 1, self.under
        while fade is not None:
            count, fade = count + 1, fade.under
        return count


def fade_from(sampler: TrajectorySampler, fade: Fade | None, switch_s: float, duration_s: float) -> Fade:
    """The cross-fade a blended switch begins: what was being commanded (`sampler`, itself switched to through
    `fade`) from `switch_s` on its clock on, to be faded out over `duration_s`.

    At most `MAX_FADES` run at once. WHY a cap (CONTRACT amendment 8, round 2; Zach, 2026-12-02: "JTC just
    blends between Trajectories", however often the layer above sends one): every running fade is sampled on
    every tick, so a tree that submits again each tick with a long blend (ARCHITECTURE D11's keep-fresh loop)
    made a tick cost one more trajectory sample per submit, and overflowed the stack near 500 of them.

    When `MAX_FADES` are still running, the fade this switch interrupts (the one bringing `sampler` in) is
    let go instead of kept under the new one. Of its two sides the one carrying less of the command goes:
    `sampler` while its weight is under a half (it had hardly come in; what it was fading from runs on, the
    fades under it too), else everything under it. The side kept is shifted by a constant, the gap between it
    and the command at `switch_s`, so the position and effort never step; the gap fades out with that side.
    The commanded velocity does step, by the weight let go (at most a half) times the two sides' velocity
    difference plus that fade's own term; for a submit every tick the weight is w(dt / blend_s).

    WHY the interrupted fade and not the oldest: while submits keep coming the newest trajectory has had no
    time to gain weight, so letting it go changes nothing, and the older fades run to their ends and make
    room for the next ones (the command stays about one blend behind). Freezing the oldest instead would
    hold the arm on the first trajectory for as long as submits keep coming.
    """
    running = None if fade is None else fade.still_running_at(switch_s)
    if running is None or running.depth < MAX_FADES:
        return Fade(sampler, running, switch_s, duration_s)
    weight, _, _ = smoothstep(switch_s / running.duration_s)  # how far `sampler` had come in
    if weight < 0.5:
        kept = Fade(running.sampler, running.under, running.switch_s + switch_s, duration_s)
    else:
        kept = Fade(sampler, None, switch_s, duration_s)
    position, _, effort = commanded_at(sampler, running, switch_s)
    kept_position, _, kept_effort = kept.old(0.0)
    return replace(kept, shift=(position - kept_position, effort - kept_effort))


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
    old_position, old_velocity, _ = fade.old(time)
    old_acceleration = acceleration_commanded_at(fade.sampler, fade.under, fade.switch_s + time)
    weight, slope, curvature = smoothstep(time / fade.duration_s)
    return (
        (1.0 - weight) * old_acceleration
        + weight * acceleration
        + 2.0 * (slope / fade.duration_s) * (velocity - old_velocity)
        + (curvature / fade.duration_s**2) * (position - old_position)
    )
