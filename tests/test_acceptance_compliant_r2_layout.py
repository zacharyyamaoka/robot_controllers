"""Acceptance 9.11.5 (round 2, rung 1b): `LayoutController` takes a `CompliantJointTrajectory`. With no columns it is
the plain trajectory's controller exactly; with columns each joint's stiffness, damping and cap are sampled where that
joint's position is (clock + its lookahead); the placements that cannot carry gains refuse them; and on the five-bar
twin the touch ladder's columns reach the command with the bus-delay lookahead on. Ruler round 2, written 2026-12-02
before the round-2 build; read-only to the builder.
"""

from __future__ import annotations

import numpy as np
import pytest

from robot_controllers.controllers.layout import LayoutConfig, LayoutController
from robot_controllers.models import PD, Layout

from test_acceptance_compliant_common import columns_for, compliant_type, jittered, measured, same_command, wavy

LOOKAHEAD = (0.004, 0.011, 0.0)


def wrap(trajectory, plain: bool):
    return compliant_type().plain(trajectory) if plain else trajectory


CONFIGS = {
    "default": LayoutConfig(),
    "lookahead_secant": LayoutConfig(layout=Layout("trajectory", "board", lookahead_s=LOOKAHEAD,
                                                   interpolation="secant_mid_ff"), control_period_s=0.02),
    "capped_tolerant": LayoutConfig(layout=Layout("trajectory", "board", lookahead_s=0.0055, interpolation="secant"),
                                    max_effort_nm=(4.0, 3.0, 0.9), path_tolerance_rad=0.3, control_period_s=0.02),
    "scheduled": LayoutConfig(feedback=PD((30.0, 20.0, 5.0), (1.0, 0.5, 0.1)),
                              layout=Layout("trajectory", "board_scheduled", lookahead_s=LOOKAHEAD)),
    "host_pd": LayoutConfig(feedback=PD((30.0, 20.0, 5.0), (1.0, 0.5, 0.1)), layout=Layout("trajectory", "host")),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_with_no_columns_the_layout_controller_is_the_plain_ones(name):
    config = CONFIGS[name]
    first, second = wavy(), wavy(0.8, 0.011, phase=0.4)
    plain = LayoutController(first, config)
    twin = LayoutController(wrap(first, True), config)
    for k in range(150):
        if k == 40:
            plain.replace_input(second)
            twin.replace_input(wrap(second, True))
        state = measured(position=(0.1 + 0.002 * k, -0.2, 0.4))
        a, _ = plain.tick(state, jittered(k))
        b, _ = twin.tick(state, jittered(k))
        assert same_command(b, a), f"{name} tick {k}: {b!r} != {a!r}"
        assert twin.status == plain.status and twin.clock_s == plain.clock_s, f"{name} tick {k}"
    assert plain.status in ("done", "aborted")  # the tolerant config may abort on the drifting state: both did


def expected_linear(column, t, time):
    time = min(max(time, t[0]), t[-1])
    upper = int(np.searchsorted(t, time, side="left"))
    if upper < len(t) and abs(t[upper] - time) < 1e-12:
        return column[upper].copy()
    lower = upper - 1
    weight = (time - t[lower]) / (t[upper] - t[lower])
    return (1.0 - weight) * column[lower] + weight * column[upper]


def per_joint_sample(column, t, clock, lookaheads):
    return np.array([expected_linear(column, t, clock + la)[j] for j, la in enumerate(lookaheads)])


@pytest.mark.parametrize("config_cap", [None, (5.0, 2.0, 0.5)])
def test_board_columns_are_sampled_at_each_joints_own_lookahead(config_cap):
    trajectory = wavy()
    columns = columns_for(trajectory, nan_cell=True)
    message = compliant_type()(trajectory=trajectory, **columns)
    cap = None if config_cap is None else tuple(float(v) for v in config_cap)
    config = LayoutConfig(layout=Layout("trajectory", "board", lookahead_s=LOOKAHEAD, interpolation="secant_mid_ff"),
                          max_effort_nm=cap, control_period_s=0.02)
    controller = LayoutController(message, config)
    plain = LayoutController(trajectory, config)
    t = np.asarray(trajectory.t)
    for k in range(80):
        command, _ = controller.tick(measured(), jittered(k))
        reference, _ = plain.tick(measured(), jittered(k))
        clock = controller.clock_s
        np.testing.assert_array_equal(command.position, reference.position)  # the columns never move the arm
        np.testing.assert_array_equal(command.velocity, reference.velocity)
        np.testing.assert_array_equal(command.feedforward_effort, reference.feedforward_effort)
        for name in ("stiffness", "damping"):
            np.testing.assert_allclose(getattr(command, name), per_joint_sample(columns[name], t, clock, LOOKAHEAD),
                                       rtol=0, atol=1e-12, equal_nan=True, err_msg=f"tick {k} {name}")
        column = per_joint_sample(columns["max_effort"], t, clock, LOOKAHEAD)
        if cap is None:
            expected = column
        else:
            c = np.asarray(cap)
            expected = np.where(np.isnan(c), column, np.where(np.isnan(column), c, np.minimum(column, c)))
        np.testing.assert_allclose(command.max_effort, expected, rtol=0, atol=1e-12, equal_nan=True,
                                   err_msg=f"tick {k} max_effort")
    # a NaN cell (the wrist from a third of the way on) went out as NaN: that board's default
    assert np.isnan(command.stiffness[2])


def test_under_a_gain_schedule_a_numeric_cell_wins_and_a_nan_cell_keeps_the_schedule():
    trajectory = wavy()
    columns = columns_for(trajectory, nan_cell=True)
    config = CONFIGS["scheduled"]
    controller = LayoutController(compliant_type()(trajectory=trajectory, stiffness=columns["stiffness"]), config)
    scheduled = LayoutController(trajectory, config)
    t = np.asarray(trajectory.t)
    for k in range(80):
        command, _ = controller.tick(measured(), jittered(k))
        reference, _ = scheduled.tick(measured(), jittered(k))
        cell = per_joint_sample(columns["stiffness"], t, controller.clock_s, LOOKAHEAD)
        np.testing.assert_allclose(command.stiffness, np.where(np.isnan(cell), reference.stiffness, cell), rtol=0,
                                   atol=1e-12, err_msg=f"tick {k}")
        np.testing.assert_array_equal(command.damping, reference.damping)  # no damping column: the schedule's


@pytest.mark.parametrize("placement", ["host", "split"])
def test_host_and_split_refuse_a_gain_column_and_change_nothing(placement):
    trajectory = wavy()
    gains = PD((30.0, 20.0, 5.0), (1.0, 0.5, 0.1))
    config = LayoutConfig(feedback=gains, layout=Layout("trajectory", placement))
    with_gains = compliant_type()(trajectory=trajectory, stiffness=columns_for(trajectory)["stiffness"])
    with pytest.raises(ValueError):
        LayoutController(with_gains, config)
    controller = LayoutController(trajectory, config)
    twin = LayoutController(trajectory, config)
    for k in range(10):
        controller.tick(measured(), jittered(k))
        twin.tick(measured(), jittered(k))
    with pytest.raises(ValueError):
        controller.replace_input(with_gains)
    for k in range(10, 30):
        a, _ = controller.tick(measured(), jittered(k))
        b, _ = twin.tick(measured(), jittered(k))
        assert same_command(a, b), f"tick {k}: the refused input changed something"
    # a cap-only input is taken on the host
    capped = compliant_type()(trajectory=trajectory, max_effort=columns_for(trajectory)["max_effort"])
    command, _ = LayoutController(capped, config).tick(measured(), 0.0)
    np.testing.assert_allclose(command.max_effort, columns_for(trajectory)["max_effort"][0])


# ── on the five-bar twin, with the touch ladder's lookahead ───────────────────────────────────────────────────


def test_the_touch_ladders_columns_reach_the_command_with_the_lookahead_on():
    pytest.importorskip("mujoco")
    from robot_controllers.bench import touch

    episode = touch.TouchEpisode("soft_z_05", "free", 100.0, None, "R2", "none", lookahead="calibrated")
    message = touch.touch_trajectory(episode)
    log = touch.run_touch_episode(episode)
    lookaheads = np.asarray(touch.TOUCH_LOOKAHEAD_MS) / 1e3
    assert log.controller == touch.touch_controller_spec(episode).name
    clocks = np.asarray(log.tick_t) - float(log.tick_t[0])
    softened = 0
    for k, clock in enumerate(clocks):
        expected = np.array([message.gains_at(clock + la, extrapolate="clamp")[0][j]
                             for j, la in enumerate(lookaheads)])
        np.testing.assert_allclose(log.cmd_stiffness[k], expected, rtol=1e-12, atol=1e-12, equal_nan=True,
                                   err_msg=f"tick {k} at clock {clock}")
        softened += bool(np.nanmin(expected) < np.nanmax(log.cmd_stiffness[0]))
    assert softened > 10  # the band really softened the z joints in the commands the boards got
