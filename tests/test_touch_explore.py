"""The force-limited Z exploration (docs/force_limited_z.md): its enumeration, its controllers' messages, the
position-slip filter on its own, and one episode equal to the frozen study's."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from robot_msgs.trajectory import CompliantJointTrajectory, JointTrajectory  # noqa: E402

from robot_controllers.bench import touch  # noqa: E402
from robot_controllers.bench import touch_explore as X  # noqa: E402
from robot_controllers.bench.fivebar import FIVEBAR_JOINTS, FIVEBAR_TRUTH, fivebar_board_config  # noqa: E402


def test_the_enumeration_is_765_episodes_in_17_variants_and_the_middle_rung_30():
    episodes = X.episodes()
    assert len(X.VARIANTS) == 17
    assert len(episodes) == 765
    assert len({e.key for e in episodes}) == 765
    middle = X.middle_rung()
    assert len(middle) == 30
    assert {e.key for e in middle} <= {e.key for e in episodes}
    assert {e.controller for e in middle} == set(X.CONTROLLERS)
    assert sum(X.traced(e) for e in episodes) == 160


def test_stiff_today_is_the_frozen_nominal_and_coulomb_only_changes_the_effort():
    episode = X.ExploreEpisode("stiff_today", "rigid_body", "cruise", "belt", 100.0, "R1", "none")
    assert X.message(episode) is touch.nominal_trajectory("R1", "descent", 100.0)
    coulomb = X.nominal("R1", "cruise", 100.0, "rigid_body_coulomb")
    base = X.nominal("R1", "cruise", 100.0, "rigid_body")
    np.testing.assert_array_equal(coulomb.positions, base.positions)
    moving = np.abs(np.asarray(base.velocities)) > 0.05
    difference = np.asarray(coulomb.effort) - np.asarray(base.effort)
    coulomb_nm = np.broadcast_to(np.asarray(FIVEBAR_TRUTH.coulomb_nm), difference.shape)
    np.testing.assert_allclose(np.abs(difference[moving]), coulomb_nm[moving], rtol=1e-3)


def test_decel_reaches_the_planned_surface_at_rest_and_crosses_the_band_top_with_cruise():
    pose = touch.touch_pose("R2")
    decel = X.nominal("R2", "decel", 100.0, "rigid_body")
    cruise = X.nominal("R2", "cruise", 100.0, "rigid_body")
    from robot_controllers.bench.fivebar import tool_position

    z = tool_position(np.asarray(decel.positions))[:, 2]
    assert z[-1] == pytest.approx(pose.grasp_position_m[2], abs=1e-9)
    np.testing.assert_allclose(np.asarray(decel.velocities)[-1], 0.0, atol=1e-12)
    band = touch.band_time_s(100.0)
    for path in (decel, cruise):
        zz = tool_position(np.asarray(path.positions))[:, 2]
        assert np.interp(band, path.t, zz) == pytest.approx(pose.grasp_position_m[2] + touch.BAND_ABOVE_M, abs=1e-6)
    assert X.planned_end_z_m(X.ExploreEpisode("stiff_today", "rigid_body", "decel", "free", 100.0, "R2", "none")) == \
        pytest.approx(pose.grasp_position_m[2], abs=1e-9)


def test_limp_z_drops_the_z_stiffness_to_zero_and_keeps_the_deployed_damping():
    episode = X.ExploreEpisode("limp_z", "rigid_body", "cruise", "belt", 100.0, "R2", "none")
    msg = X.message(episode)
    assert isinstance(msg, CompliantJointTrajectory)
    board = fivebar_board_config()
    t = np.asarray(msg.nominal().t)
    after = t >= touch.band_time_s(100.0)
    z = touch.z_joints("R2")
    for j, joint in enumerate(FIVEBAR_JOINTS):
        column = np.asarray(msg.stiffness)[:, j]
        if joint in z:
            assert np.all(column[after] == 0.0)
            assert column[0] == pytest.approx(board.kp_nm_rad[j])
            np.testing.assert_allclose(np.asarray(msg.damping)[:, j], board.kd_nm_s_rad[j])
        else:
            assert np.all(np.isnan(column))


def test_torque_limit_cells_are_feedforward_friction_and_the_lever_share_inside_the_band():
    episode = X.ExploreEpisode("torque_limit_z_10", "rigid_body", "cruise", "item_early", 100.0, "R1", "none")
    msg = X.message(episode)
    assert msg.stiffness is None and msg.damping is None
    caps = np.asarray(fivebar_board_config().torque_cap_nm)
    t = np.asarray(msg.nominal().t)
    cells = np.asarray(msg.max_effort)
    before = t <= touch.band_time_s(100.0) - touch.RAMP_S
    np.testing.assert_allclose(cells[before], np.broadcast_to(caps, cells[before].shape))
    k = int(np.nonzero(t >= touch.band_time_s(100.0))[0][0])
    lever = np.abs(np.asarray(X.pose_lever("R1")))
    expected = np.minimum(caps, np.abs(np.asarray(msg.nominal().effort)[k]) + np.asarray(FIVEBAR_TRUTH.coulomb_nm)
                          + lever * 10.0)
    np.testing.assert_allclose(cells[k], expected)


class _Command:
    def __init__(self, position, velocity):
        self.position, self.velocity = np.asarray(position, float), np.asarray(velocity, float)

    def replace(self, **fields):
        out = _Command(self.position, self.velocity)
        for name, value in fields.items():
            setattr(out, name, np.asarray(value, float))
        return out


def test_the_slip_pulls_a_deep_command_up_to_e_max_and_latches_after_five_ticks():
    pose = touch.touch_pose("R1")
    q = np.asarray(pose.grasp_q)
    slip = X.PositionSlip("R1", 10.0, band_s=0.0)
    assert slip.e_max_m == pytest.approx(10.0 / X.tip_stiffness_n_m("R1"))
    lever = X.tip_lever(q)
    deep = q - lever / float(lever @ lever) * 0.020  # 20 mm deeper than measured
    command = _Command(deep, np.ones(6))
    for tick in range(4):
        out = slip.filter(float(tick), command, q)
        gap = X.tip_height_m(q) - X.tip_height_m(out.position)
        assert gap == pytest.approx(slip.e_max_m, abs=2e-5)
        assert np.all(out.velocity[slip.mask] == 0.0) and np.all(out.velocity[~slip.mask] == 1.0)
        np.testing.assert_array_equal(out.position[~slip.mask], deep[~slip.mask])
    assert slip.latched is None
    fifth = slip.filter(4.0, command, q)
    assert slip.latched is not None and slip.latched_t == 4.0
    later = slip.filter(5.0, _Command(deep - 0.1, np.ones(6)), q + 0.05)
    np.testing.assert_array_equal(later.position, fifth.position)
    np.testing.assert_array_equal(later.velocity, np.zeros(6))


def test_the_slip_leaves_a_command_within_e_max_alone_and_does_nothing_before_the_band():
    q = np.asarray(touch.touch_pose("R2").grasp_q)
    slip = X.PositionSlip("R2", 5.0, band_s=1.0)
    command = _Command(q - 1.0, np.ones(6))
    assert slip.filter(0.5, command, q) is command  # before the band top
    near = _Command(q, np.ones(6))
    assert slip.filter(1.5, near, q) is near
    assert slip.run == 0


def test_static_bind_force_names_the_press_a_symmetric_cap_actually_holds():
    bind = X.static_bind_force_n("R1", 10.0)
    assert set(bind) == set(FIVEBAR_JOINTS)
    finite = [v for v in bind.values() if v is not None]
    assert finite and all(v >= 0.0 for v in finite)
    assert min(finite) > 10.0  # gravity and the press oppose on every lever: the cap binds past F_max


def test_one_stiff_today_episode_equals_the_frozen_jtc_deployed_row():
    episode = X.ExploreEpisode("stiff_today", "rigid_body", "cruise", "belt", 50.0, "R1", "none")
    log, plant = X.run_explore_episode(episode)
    row = X.explore_row(episode, log, plant)
    frozen = touch.touch_row(episode.frozen(), touch.run_touch_episode(episode.frozen()))
    for name in ("first_hit_peak_n", "press_peak_n", "gear_load_ratio_max", "belt_gap_mm"):
        assert row["metrics"][name] == pytest.approx(frozen["metrics"][name], rel=1e-12)
    assert math.isfinite(row["metrics"]["torque_rate_rms_nm_s"])
    assert isinstance(X.message(episode), JointTrajectory)
