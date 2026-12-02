"""Acceptance J4: predicted_state(at_s) -> the positions, velocities and accelerations the controller WILL command at
at_s on the active clock: holding the end sample (at rest) after the end, and following an accepted pending
trajectory after its switch time.

Stock semantics checked: ros2_control joint_trajectory_controller trajectory replacement,
https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html
(the bridge point is "sampled from the old trajectory at the handoff instant"; after the last point its position
is held).
"""

from __future__ import annotations

import numpy as np

from test_acceptance_submit_common import cruise, jtc, oracle, pva, run, tick, trajectory_from


def accelerating(duration_s: float = 1.0):
    """Shoulder q = 0.1 + 0.4 t^2 (v = 0.8 t, a = 0.8); elbow still."""
    return trajectory_from(lambda t: ((0.1 + 0.4 * t * t, 0.2), (0.8 * t, 0.0)), duration_s)


def test_inside_the_active_trajectory_it_is_the_sample_there():
    """J4: before the end and with nothing pending, predicted_state(at_s) = the active trajectory at at_s."""
    controller = jtc(accelerating())
    run(controller, 10)
    for at_s in (0.1, 0.257, 0.5, 0.99):
        position, velocity, acceleration = pva(controller.predicted_state(at_s))
        expected_position, expected_velocity = oracle(accelerating(), at_s)
        np.testing.assert_allclose(position, expected_position, atol=1e-12)
        np.testing.assert_allclose(velocity, expected_velocity, atol=1e-12)
        np.testing.assert_allclose(acceleration, [0.8, 0.0], atol=1e-9)


def test_it_is_what_the_controller_then_commands():
    """J4: "WILL command": the tick that lands on at_s commands exactly predicted_state(at_s)."""
    controller = jtc(accelerating())
    tick(controller)
    position, velocity, _ = pva(controller.predicted_state(0.37))
    for _ in range(36):
        command = tick(controller)
    command = tick(controller)  # clock 0.37
    np.testing.assert_allclose(command.position, position, atol=1e-12)
    np.testing.assert_allclose(command.velocity, velocity, atol=1e-12)


def test_after_the_end_it_holds_the_end_sample_at_rest():
    """J4: past the end, position = the last sample, velocity = acceleration = 0 (the hold)."""
    controller = jtc(accelerating())
    tick(controller)
    position, velocity, acceleration = pva(controller.predicted_state(3.0))
    np.testing.assert_allclose(position, [0.5, 0.2], atol=1e-12)
    np.testing.assert_array_equal(velocity, [0.0, 0.0])
    np.testing.assert_array_equal(acceleration, [0.0, 0.0])


def test_after_a_pending_switch_it_follows_the_pending_trajectory():
    """J4: with an accepted pending trajectory at at_s = 0.6, predicted_state(0.9) = pending.sample(0.3), and
    before 0.6 it is still the active one."""
    controller = jtc()
    run(controller, 10)
    pending = cruise(speed=-0.2, start=0.3)
    assert controller.submit(pending, at_s=0.6, name="next").accepted
    before, _, _ = pva(controller.predicted_state(0.4))
    np.testing.assert_allclose(before, [0.2, 0.2], atol=1e-12)
    position, velocity, _ = pva(controller.predicted_state(0.9))
    expected_position, expected_velocity = oracle(pending, 0.3)
    np.testing.assert_allclose(position, expected_position, atol=1e-12)
    np.testing.assert_allclose(velocity, expected_velocity, atol=1e-12)
    end_position, end_velocity, _ = pva(controller.predicted_state(0.6 + 5.0))
    np.testing.assert_allclose(end_position, pending.positions[-1], atol=1e-12)
    np.testing.assert_array_equal(end_velocity, [0.0, 0.0])


def test_after_the_switch_at_s_is_on_the_new_active_clock():
    """J4: once the pending one is active, predicted_state reads the new active clock (what clock_s reports)."""
    controller = jtc()
    run(controller, 10)
    nxt = cruise(speed=-0.2, start=0.3)
    assert controller.submit(nxt, at_s=0.6, name="next").accepted
    run(controller, 60)
    assert controller.active_name == "next"
    position, _, _ = pva(controller.predicted_state(0.5))
    np.testing.assert_allclose(position, oracle(nxt, 0.5)[0], atol=1e-12)


def test_prediction_does_not_change_the_commands():
    """J4/J7: asking predicted_state is a query: commands stay bit-for-bit those of an unqueried twin."""
    controller, twin = jtc(accelerating()), jtc(accelerating())
    for k in range(120):
        controller.predicted_state(0.01 * k + 0.003)
        np.testing.assert_array_equal(tick(controller).position, tick(twin).position)
