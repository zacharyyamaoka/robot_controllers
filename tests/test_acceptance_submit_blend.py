"""Acceptance J5: the opt-in blend. Config blend_s (default 0.0 = the exact switch of J2). With blend_s > 0 a
trajectory that activates away from the commanded state is cross-faded in over blend_s with a C2 smoothstep weight
w(s) = 10 s^3 - 15 s^4 + 6 s^5, s = tau / blend_s, tau = time since the switch; the old trajectory continues (or
holds at rest past its end) underneath, and the velocity command is the time derivative of the position command:

    q = (1 - w) q_old(at_s + tau) + w q_new(tau)
    v = (1 - w) v_old(at_s + tau) + w v_new(tau) + (dw/dtau) (q_new(tau) - q_old(at_s + tau))

Stock semantics checked: https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html
(stock promises a smooth transition from the old trajectory sampled at the handoff instant; the stock engine does it
with a spline bridge, this contract with a cross-fade, which the contract fixes).
Zach, 2026-12-02: "JTC just blends between Trajectories".
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig

from test_acceptance_submit_common import cruise, jtc, oracle, run, tick

BLEND_S = 0.2


def smoothstep(s: float) -> tuple[float, float]:
    """C2 smoothstep weight and its derivative with respect to s, clamped to [0, 1]."""
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5, 30 * s**2 - 60 * s**3 + 30 * s**4


def expected(old, new, at_s: float, tau: float) -> tuple[np.ndarray, np.ndarray]:
    weight, slope = smoothstep(tau / BLEND_S)
    q_old, v_old = oracle(old, at_s + tau)
    if at_s + tau >= old.t[-1] - 1e-12:
        v_old = np.zeros_like(v_old)  # the old one holds at rest past its end
    q_new, v_new = oracle(new, tau)
    position = (1 - weight) * q_old + weight * q_new
    velocity = (1 - weight) * v_old + weight * v_new + (slope / BLEND_S) * (q_new - q_old)
    return position, velocity


def test_blend_s_defaults_to_zero():
    """J5: blend_s exists on JointTrajectoryConfig and defaults to 0.0 (the exact switch)."""
    fields = {f.name: f.default for f in dataclasses.fields(JointTrajectoryConfig)}
    assert fields.get("blend_s", "missing") == 0.0


def test_negative_blend_is_refused_at_config_time():
    """J5: blend_s is a duration: finite and >= 0."""
    with pytest.raises(ValueError):
        JointTrajectoryConfig(blend_s=-0.1)


def test_a_blended_switch_away_from_the_commanded_state_is_the_smoothstep_cross_fade():
    """J5: every tick from the switch to blend_s after it commands the cross-fade formula (position and velocity)."""
    old = cruise()  # at 0.5: q = 0.25, v = 0.5
    new = cruise(speed=-0.3, start=0.40, elbow=0.30)  # 0.15 rad and 0.1 rad away, other speed
    controller = jtc(old, blend_s=BLEND_S)
    run(controller, 10)
    assert controller.submit(new, at_s=0.5, name="fade").accepted
    run(controller, 40)  # clock 0.10 .. 0.49
    for k in range(25):  # tau = 0.00 .. 0.24
        command = tick(controller)
        tau = 0.01 * k
        position, velocity = expected(old, new, 0.5, tau)
        np.testing.assert_allclose(command.position, position, atol=1e-9, err_msg=f"tau={tau}")
        np.testing.assert_allclose(command.velocity, velocity, atol=1e-9, err_msg=f"tau={tau}")


def test_the_first_blended_tick_is_where_the_old_trajectory_was_heading():
    """J5: at tau = 0 the weight is 0: no position step at the switch however far away the new start is."""
    old, new = cruise(), cruise(speed=0.0, start=1.0)
    controller = jtc(old, blend_s=BLEND_S)
    run(controller, 50)  # clock 0.00 .. 0.49
    assert controller.submit(new, at_s=0.5, name="far").accepted
    command = tick(controller)  # clock 0.50, tau 0
    np.testing.assert_allclose(command.position, oracle(old, 0.5)[0], atol=1e-12)


def test_after_blend_s_the_command_is_exactly_the_new_trajectory():
    """J5: once tau >= blend_s the old trajectory has no say: command = new.sample(tau)."""
    old, new = cruise(), cruise(speed=-0.3, start=0.40)
    controller = jtc(old, blend_s=BLEND_S)
    run(controller, 50)
    assert controller.submit(new, at_s=0.5, name="fade").accepted
    commands = run(controller, 40)  # tau 0.00 .. 0.39
    for k in range(21, 40):
        position, velocity = oracle(new, 0.01 * k)
        np.testing.assert_allclose(commands[k].position, position, atol=1e-12)
        np.testing.assert_allclose(commands[k].velocity, velocity, atol=1e-12)


def test_the_old_trajectory_holds_underneath_when_it_has_ended():
    """J5: switching past the old end, the old side of the fade is its held end sample at rest."""
    old, new = cruise(duration_s=1.0), cruise(speed=0.2, start=0.3, duration_s=1.0)
    controller = jtc(old, blend_s=BLEND_S)
    tick(controller)
    assert controller.submit(new, at_s=1.2, name="from_hold").accepted
    run(controller, 119)  # clock 0.01 .. 1.19
    for k in range(20):
        command = tick(controller)
        position, velocity = expected(old, new, 1.2, 0.01 * k)
        np.testing.assert_allclose(command.position, position, atol=1e-9)
        np.testing.assert_allclose(command.velocity, velocity, atol=1e-9)


def test_the_blended_velocity_is_consistent_with_the_blended_position():
    """J5: "the velocity command consistent with the position command": over a 1 ms grid, the position step equals
    the trapezoid of the commanded velocity to O(dt^3)."""
    old, new = cruise(), cruise(speed=-0.3, start=0.45, elbow=0.1)
    controller = jtc(old, blend_s=BLEND_S)
    dt = 1e-3
    run(controller, 500, dt)  # clock 0 .. 0.499
    assert controller.submit(new, at_s=0.5, name="fade").accepted
    commands = run(controller, 260, dt)
    for before, after in zip(commands, commands[1:], strict=False):
        step = after.position - before.position
        trapezoid = 0.5 * (after.velocity + before.velocity) * dt
        np.testing.assert_allclose(step, trapezoid, atol=2e-7)


def test_blend_zero_is_the_exact_switch():
    """J5/J2: blend_s = 0.0 switches exactly: the first tick past at_s is the new trajectory at its overshoot."""
    old, new = cruise(), cruise(speed=-0.3, start=0.9)
    controller = jtc(old, blend_s=0.0)
    run(controller, 50)
    assert controller.submit(new, at_s=0.495, name="snap").accepted
    command = tick(controller)  # clock 0.50
    np.testing.assert_allclose(command.position, oracle(new, 0.005)[0], atol=1e-12)
