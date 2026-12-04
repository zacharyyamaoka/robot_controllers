"""Acceptance 9.2 (the columns): each tick the active trajectory's stiffness, damping and max_effort, sampled where the
JTC samples it, go into the ServoCommand — per joint, in order, interpolated, NaN passed through, an absent column None,
the config cap never raised, held after the end, latched by an abort, switched (not faded) by a submit. Ruler, written
2026-12-02 before the build; read-only to the builder."""

from __future__ import annotations

import numpy as np
import pytest

from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

from test_acceptance_compliant_common import columns_for, compliant_type, measured, wavy


def compliant_controller(message, config=None):
    from robot_controllers.controllers.compliant_trajectory import CompliantTrajectoryController

    return CompliantTrajectoryController(message, config)


def message_with(trajectory=None, *, nan_cell=False, drop=(), **overrides):
    trajectory = wavy() if trajectory is None else trajectory
    columns = columns_for(trajectory, nan_cell=nan_cell)
    for name in drop:
        columns[name] = None
    columns.update(overrides)
    return compliant_type()(trajectory=trajectory, **columns)


def expected_linear(column: np.ndarray, t: np.ndarray, time: float) -> np.ndarray:
    """The oracle: per joint np.interp on the sample grid, ends held; NaN strictly between when a neighbour is NaN."""
    time = min(max(time, t[0]), t[-1])
    upper = int(np.searchsorted(t, time, side="left"))
    if upper < len(t) and abs(t[upper] - time) < 1e-12:
        return column[upper].copy()
    lower = upper - 1
    weight = (time - t[lower]) / (t[upper] - t[lower])
    return (1.0 - weight) * column[lower] + weight * column[upper]


def test_each_tick_sends_the_columns_sampled_at_the_controllers_clock_per_joint():
    message = message_with()
    t = message.nominal().t
    columns = columns_for(message.nominal())
    controller = compliant_controller(message)
    clock = 0.0
    dts = (0.02, 0.013, 0.021, 0.02, 0.037, 0.02)
    for k in range(60):
        dt = 0.0 if k == 0 else dts[k % len(dts)]  # the first tick samples t = 0 (amendment 1.6)
        command, _ = controller.tick(measured(), dt)
        clock = controller.clock_s
        for name in ("stiffness", "damping", "max_effort"):
            sent = getattr(command, name)
            assert sent is not None, f"tick {k}: {name} dropped"
            np.testing.assert_allclose(sent, expected_linear(columns[name], t, clock), rtol=0, atol=1e-12,
                                       err_msg=f"tick {k} {name} at clock {clock}")
    assert clock > t[-1]  # it ran past the end: the last checks were the held last row


def test_an_off_grid_tick_interpolates_and_does_not_hold():
    message = message_with()
    controller = compliant_controller(message)
    controller.tick(measured(), 0.0)
    command, _ = controller.tick(measured(), 0.0105)  # between samples 1 (0.007) and 2 (0.014)
    columns = columns_for(message.nominal())
    weight = (0.0105 - 0.007) / 0.007
    expected = (1 - weight) * columns["stiffness"][1] + weight * columns["stiffness"][2]
    np.testing.assert_allclose(command.stiffness, expected, rtol=0, atol=1e-12)
    assert not np.allclose(command.stiffness, columns["stiffness"][1])  # a held value would fail here


def test_a_nan_cell_goes_out_as_that_servos_board_default():
    message = message_with(nan_cell=True)
    controller = compliant_controller(message)
    controller.tick(measured(), 0.0)
    for _ in range(40):
        command, _ = controller.tick(measured(), 0.02)
    assert np.isnan(command.stiffness[2])  # the wrist: board default
    assert np.isfinite(command.stiffness[:2]).all() and np.isfinite(command.damping).all()


def test_an_absent_column_is_none_in_the_command():
    controller = compliant_controller(message_with(drop=("damping", "max_effort")))
    command, _ = controller.tick(measured(), 0.0)
    assert command.stiffness is not None
    assert command.damping is None and command.max_effort is None


@pytest.mark.parametrize(
    ("config_cap", "column", "expected"),
    [
        ((4.0, 1.0, 9.0), (5.0, 0.5, np.nan), (4.0, 0.5, 9.0)),  # min where both; the config where the cell is NaN
        (None, (5.0, 0.5, np.nan), (5.0, 0.5, np.nan)),  # no config cap: the column as it is
        (2.0, (5.0, 0.5, np.nan), (2.0, 0.5, 2.0)),  # a scalar config cap: never raised by the column
    ],
)
def test_max_effort_is_the_column_never_above_the_configs_cap(config_cap, column, expected):
    trajectory = wavy()
    cap = np.tile(np.asarray(column, dtype=float), (len(trajectory), 1))
    controller = compliant_controller(
        message_with(trajectory, max_effort=cap), JointTrajectoryConfig(max_effort_nm=config_cap)
    )
    command, _ = controller.tick(measured(), 0.0)
    np.testing.assert_array_equal(command.max_effort, np.asarray(expected, dtype=float))


def test_without_a_max_effort_column_the_configs_cap_goes_out_as_the_jtcs():
    config = JointTrajectoryConfig(max_effort_nm=(4.0, 1.0, 9.0))
    controller = compliant_controller(message_with(drop=("max_effort",)), config)
    jtc = JointTrajectoryController(wavy(), config)
    command, _ = controller.tick(measured(), 0.0)
    reference, _ = jtc.tick(measured(), 0.0)
    np.testing.assert_array_equal(command.max_effort, reference.max_effort)


def test_after_the_end_the_last_rows_columns_are_held_with_the_position():
    message = message_with()
    columns = columns_for(message.nominal())
    controller = compliant_controller(message)
    controller.tick(measured(), 0.0)
    for _ in range(80):
        command, _ = controller.tick(measured(), 0.02)
    assert controller.status == "done"
    for name in ("stiffness", "damping", "max_effort"):
        np.testing.assert_array_equal(getattr(command, name), columns[name][-1])
    np.testing.assert_array_equal(command.velocity, np.zeros(3))


def test_an_abort_latches_the_columns_of_the_abort_tick():
    message = message_with()
    columns = columns_for(message.nominal())
    controller = compliant_controller(message, JointTrajectoryConfig(path_tolerance_rad=0.2))
    controller.tick(measured(), 0.0)
    controller.tick(measured(), 0.02)
    clock = controller.clock_s + 0.02
    far = measured(position=(1.5, -0.2, 0.4))
    aborted, _ = controller.tick(far, 0.02)
    assert controller.status == "aborted"
    t = message.nominal().t
    np.testing.assert_allclose(aborted.stiffness, expected_linear(columns["stiffness"], t, clock), atol=1e-12)
    later, _ = controller.tick(far, 0.02)
    assert later == aborted  # the hold is latched: the same command, columns included


def test_a_submitted_plain_trajectory_clears_the_columns_from_its_switch_tick():
    controller = compliant_controller(message_with())
    controller.tick(measured(), 0.0)
    for _ in range(5):
        controller.tick(measured(), 0.02)
    switch = controller.clock_s + 0.05
    assert controller.submit(wavy(), at_s=switch, name="plain").accepted
    seen_before = seen_after = False
    for _ in range(10):
        command, _ = controller.tick(measured(), 0.02)
        if controller.active_name == "plain":
            assert command.stiffness is None and command.damping is None and command.max_effort is None
            seen_after = True
        else:
            assert command.stiffness is not None
            seen_before = True
    assert seen_before and seen_after


def test_a_blended_submit_fades_the_position_but_switches_the_columns():
    first = message_with()
    second_trajectory = wavy(phase=0.0)
    second_columns = {name: values * 0.5 for name, values in columns_for(second_trajectory).items()}
    second = compliant_type()(trajectory=second_trajectory, **second_columns)
    controller = compliant_controller(first, JointTrajectoryConfig(blend_s=0.2))
    jtc = JointTrajectoryController(first.nominal(), JointTrajectoryConfig(blend_s=0.2))
    controller.tick(measured(), 0.0)
    jtc.tick(measured(), 0.0)
    for _ in range(5):
        controller.tick(measured(), 0.02)
        jtc.tick(measured(), 0.02)
    switch = controller.clock_s + 0.04
    assert controller.submit(second, at_s=switch, name="second").accepted
    assert jtc.submit(second_trajectory, at_s=switch, name="second").accepted
    switched = 0
    for _ in range(12):
        command, _ = controller.tick(measured(), 0.02)
        reference, _ = jtc.tick(measured(), 0.02)
        np.testing.assert_array_equal(command.position, reference.position)  # the fade is the JTC's
        if controller.active_name == "second":
            expected = expected_linear(second_columns["stiffness"], second_trajectory.t, controller.clock_s)
            np.testing.assert_allclose(command.stiffness, expected, atol=1e-12)  # the new columns, not a mix
            switched += 1
    assert switched >= 5


def test_replace_input_takes_a_compliant_trajectory_and_refuses_other_joints_as_the_jtc():
    controller = compliant_controller(wavy())
    command, _ = controller.tick(measured(), 0.0)
    assert command.stiffness is None
    controller.replace_input(message_with())
    command, _ = controller.tick(measured(), 0.02)
    np.testing.assert_array_equal(command.stiffness, columns_for(wavy())["stiffness"][0])
    other = message_with(wavy(joints=("a", "b", "c")))
    submission = controller.submit(other, at_s=controller.clock_s + 0.1)
    assert not submission.accepted and submission.reason == "bad_trajectory"
