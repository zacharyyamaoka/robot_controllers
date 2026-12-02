"""Acceptance J2: activation is time-exact. On the tick whose active clock crosses `at_s`, the new trajectory is
sampled at (clock - at_s), not at 0, so a decision never costs a tick of timing error (ARCHITECTURE D3).

Stock semantics checked: ros2_control joint_trajectory_controller trajectory replacement,
https://control.ros.org/master/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html
(the new trajectory's time_from_start counts from its start time, not from the update that adopts it; the
current trajectory is kept up to that start time, and a hold continues until it).
"""

from __future__ import annotations

import numpy as np
import pytest

from test_acceptance_submit_common import PERIOD_S, cruise, jtc, oracle, run, tick


def test_the_crossing_tick_samples_the_new_trajectory_at_its_overshoot():
    """J2: at_s = 0.505 between two 10 ms ticks: the tick at clock 0.51 samples the new trajectory at 0.005."""
    controller = jtc()
    run(controller, 51)  # active clock 0.00 .. 0.50
    nxt = cruise(speed=-0.4, start=0.2525)  # starts where the active one is at 0.505
    assert controller.submit(nxt, at_s=0.505, name="next").accepted
    command = tick(controller)  # the active clock reaches 0.51
    position, velocity = oracle(nxt, 0.005)
    np.testing.assert_allclose(command.position, position, atol=1e-12)
    np.testing.assert_allclose(command.velocity, velocity, atol=1e-12)
    assert controller.active_name == "next"
    assert controller.clock_s == pytest.approx(0.005, abs=1e-12)


def test_before_the_crossing_the_active_trajectory_runs_unchanged():
    """J2: every tick before the crossing commands the old trajectory exactly as with nothing pending."""
    controller, twin = jtc(), jtc()
    run(controller, 5)
    run(twin, 5)
    assert controller.submit(cruise(speed=0.0, start=0.25), at_s=0.5, name="next").accepted
    for _ in range(45):  # clocks 0.05 .. 0.49
        ours, theirs = tick(controller), tick(twin)
        np.testing.assert_array_equal(ours.position, theirs.position)
        np.testing.assert_array_equal(ours.velocity, theirs.velocity)
    assert controller.active_name != "next"


def test_a_late_tick_carries_its_whole_overshoot_into_the_new_trajectory():
    """J2: a stalled tick that jumps 37 ms past at_s commands the new trajectory 37 ms in (the schedule never slips)."""
    controller = jtc()
    run(controller, 41)  # clock 0.40
    nxt = cruise(speed=0.1, start=0.21)  # active at 0.42 is 0.21
    assert controller.submit(nxt, at_s=0.42, name="next").accepted
    command = tick(controller, 0.057)  # clock 0.457: 0.037 past at_s
    position, velocity = oracle(nxt, 0.037)
    np.testing.assert_allclose(command.position, position, atol=1e-12)
    np.testing.assert_allclose(command.velocity, velocity, atol=1e-12)
    assert controller.clock_s == pytest.approx(0.037, abs=1e-12)


@pytest.mark.parametrize("dts", [[0.01] * 300, [0.004, 0.013, 0.01, 0.027, 0.0, 0.009] * 60], ids=["even", "jitter"])
def test_after_the_switch_every_command_is_the_new_trajectory_at_its_own_clock(dts):
    """J2: from the crossing on, command(k) = new.sample(sum(dt) - at_s) for any dt sequence."""
    controller = jtc()
    at_s = 0.333
    nxt = cruise(speed=0.3, start=0.5 * at_s, duration_s=1.0)
    assert controller.submit(nxt, at_s=at_s, name="next").accepted
    clock = None
    for dt in dts:
        command = tick(controller, dt)
        clock = 0.0 if clock is None else clock + dt  # the first tick samples t = 0 (TrajectoryClock)
        if clock + 1e-9 >= at_s:
            position, _ = oracle(nxt, clock - at_s)
            np.testing.assert_allclose(command.position, position, atol=1e-9)


def test_a_start_past_the_active_end_holds_the_end_sample_until_then():
    """J1/J2: at_s past the active end: hold the end sample at rest until at_s, then switch time-exactly (stock:
    "a joint in hold mode keeps holding its position between now and the start time")."""
    controller = jtc(cruise(duration_s=1.0))  # ends at 0.5 rad
    tick(controller)
    nxt = cruise(speed=-0.5, start=0.5, duration_s=1.0)
    assert controller.submit(nxt, at_s=1.505, name="back").accepted
    commands = run(controller, 150)  # clocks 0.01 .. 1.50
    for command in commands[100:]:  # clocks 1.01 .. 1.50: the hold
        np.testing.assert_array_equal(command.position, [0.5, 0.2])
        np.testing.assert_array_equal(command.velocity, [0.0, 0.0])
    command = tick(controller)  # clock 1.51: 0.005 into "back"
    position, velocity = oracle(nxt, 0.005)
    np.testing.assert_allclose(command.position, position, atol=1e-12)
    np.testing.assert_allclose(command.velocity, velocity, atol=1e-12)
    assert controller.status == "running"
    assert controller.active_name == "back"


def test_at_s_none_runs_exactly_as_replace_input():
    """J2/J7: submit(at_s=None) with no checks configured commands bit-for-bit what replace_input commands."""
    a, b = jtc(), jtc()
    run(a, 23)
    run(b, 23)
    nxt = cruise(speed=-0.3, start=0.2)
    assert a.submit(nxt, name="now").accepted
    b.replace_input(nxt)
    for dt in [PERIOD_S, 0.013, 0.0, 0.031, 0.004] * 50:
        ours, theirs = tick(a, dt), tick(b, dt)
        np.testing.assert_array_equal(ours.position, theirs.position)
        np.testing.assert_array_equal(ours.velocity, theirs.velocity)
        assert a.status == b.status
