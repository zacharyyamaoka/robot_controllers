"""Acceptance J2 + J3 + J4, property form: a switch planned from predicted_state(at_s) is bumpless.

For random pairs of smooth trajectories where the second is built to start at predicted_state(at_s) of the first,
the commanded position step between consecutive ticks never exceeds v_max * dt + eps across the switch, for dt
jittered 0.5x-3x of the period. v_max is the largest |velocity| either trajectory reaches (densely sampled), which
bounds every chord of a piecewise-linear sampling of it, so any step larger than v_max * dt is a jump the switch
made. The continuity checks are ON, so each submit must also be accepted.

Stock semantics checked: https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html
(trajectory replacement promises "velocity continuity and no position jumps" at the handoff).
Deterministic: seeded numpy generator, no hypothesis dependency.
"""

from __future__ import annotations

import numpy as np
import pytest
from robot_msgs.trajectory import JointTrajectory

from test_acceptance_submit_common import JOINTS, PERIOD_S, jtc, measured, pva

EPS = 1e-9
SAMPLE_S = 0.002
SEEDS = range(24)


def sampled(position, velocity, duration_s: float) -> tuple[JointTrajectory, float]:
    """`position(t)`, `velocity(t)` (each -> (2,)) on a 2 ms grid, and the largest |velocity| on a 10x finer grid."""
    times = np.round(np.arange(0.0, duration_s + SAMPLE_S / 2, SAMPLE_S), 12)
    trajectory = JointTrajectory(
        t=times,
        joint_names=JOINTS,
        positions=np.array([position(t) for t in times]),
        velocities=np.array([velocity(t) for t in times]),
    )
    fine = np.linspace(0.0, duration_s, int(duration_s / SAMPLE_S) * 10 + 1)
    v_max = float(np.max(np.abs(np.array([velocity(t) for t in fine]))))
    return trajectory, v_max


def first_trajectory(rng: np.random.Generator) -> tuple[JointTrajectory, float]:
    amplitude = rng.uniform(0.05, 0.6, 2)
    omega = rng.uniform(0.5, 4.0, 2)
    phase = rng.uniform(-np.pi, np.pi, 2)
    offset = rng.uniform(-1.0, 1.0, 2)
    return sampled(
        lambda t: offset + amplitude * np.sin(omega * t + phase),
        lambda t: amplitude * omega * np.cos(omega * t + phase),
        rng.uniform(1.0, 2.5),
    )


def second_trajectory(rng: np.random.Generator, q0: np.ndarray, v0: np.ndarray) -> tuple[JointTrajectory, float]:
    """Starts at exactly (q0, v0): the initial velocity decays (time constant tau) under a 1 - cos excursion that
    starts at rest, so position(0) = q0 and velocity(0) = v0 hold by construction."""
    tau = rng.uniform(0.1, 0.6)
    bump = rng.uniform(-0.4, 0.4, 2)
    omega = rng.uniform(1.0, 5.0, 2)
    return sampled(
        lambda t: q0 + v0 * tau * (1.0 - np.exp(-t / tau)) + bump * (1.0 - np.cos(omega * t)),
        lambda t: v0 * np.exp(-t / tau) + bump * omega * np.sin(omega * t),
        rng.uniform(0.5, 2.0),
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_a_switch_planned_from_the_prediction_never_jumps(seed):
    """J2/J3/J4 property: |q(k+1) - q(k)| <= v_max * dt(k+1) + eps on every tick, across the switch, jittered dt."""
    rng = np.random.default_rng(seed)
    first, v_first = first_trajectory(rng)
    controller = jtc(first, continuity_tol_rad=1e-6, continuity_tol_rad_s=1e-6)
    dts = PERIOD_S * rng.uniform(0.5, 3.0, 400)
    clock = 0.0
    previous = controller.tick(measured(), dts[0])[0].position.copy()
    decide_at = int(rng.integers(5, 40))
    for k in range(1, decide_at):
        previous = controller.tick(measured(), dts[k])[0].position.copy()
        clock += dts[k]
    at_s = clock + rng.uniform(0.0, 0.5)  # may land between ticks and even past the first's end
    q0, v0, _ = pva(controller.predicted_state(at_s))
    second, v_second = second_trajectory(rng, q0, v0)
    result = controller.submit(second, at_s=at_s, name="second")
    assert result.accepted, (result.reason, result.detail)
    v_max = max(v_first, v_second)
    switched = False
    for k in range(decide_at, len(dts)):
        position = controller.tick(measured(), dts[k])[0].position.copy()
        step = float(np.max(np.abs(position - previous)))
        assert step <= v_max * dts[k] + EPS, (
            f"seed {seed} tick {k}: step {step:.3e} > v_max*dt {v_max * dts[k]:.3e} (at_s {at_s:.4f})"
        )
        previous = position
        switched = switched or controller.active_name == "second"
    assert switched, "the second trajectory never activated"
