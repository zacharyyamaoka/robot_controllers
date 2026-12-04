"""Acceptance 9.11.6 (round 2): the trajectory-speed sweep. Zach, 2026-12-02: "make sure that we also are able to do
like our speed sweeps on it and it tracks with low error", "from 0.1 to 1". Its legs, the mapping from a fraction of
each joint's rated speed to one time scale, the touch band at a leg's end, the 80 episodes, the gates S1 (exact command
parity with no columns) and S2 (tool p95 outside the band within 10 % of the JTC's), and parity measured on the twin.
Ruler round 2, written 2026-12-02 before the round-2 build; read-only to the builder.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from robot_controllers.bench.fivebar import (  # noqa: E402
    FIVEBAR_HOME_Q,
    FIVEBAR_JOINTS,
    FivebarFeedforward,
    fivebar_board_config,
    fivebar_targets,
    tool_position,
)

LEGS = ("path", "R1-R2", "R2-R3", "R3-R1")
FRACTIONS = (0.25, 0.50, 0.75, 1.00)
RUNS = ("jtc_deployed", "plain", "soft_z_05", "soft_z_07", "cap_only")
# bam_ws-armhold src/dev/bam_rack_twin/bam_rack_twin/hardware/speed_envelope.py:58 (RATED_VELOCITY_RAD_S)
RATED = (33.510321638291124, 33.510321638291124, 33.510321638291124, 33.09144261781249, 33.09144261781249,
         33.09144261781249)


def touch():
    from robot_controllers.bench import touch as module

    return module


def test_the_sweep_constants():
    t = touch()
    assert t.SWEEP_LEGS == LEGS
    assert tuple(map(float, t.SWEEP_FRACTIONS)) == FRACTIONS
    assert t.SWEEP_RUNS == RUNS
    np.testing.assert_allclose(t.RATED_SPEED_RAD_S, RATED, rtol=0, atol=1e-12)


def test_the_sweep_is_80_episodes_in_this_order():
    keys = [e.key for e in touch().sweep_episodes()]
    expected = [f"{leg}|{100 * fraction:g}%|{run}" for leg in LEGS for fraction in FRACTIONS for run in RUNS]
    assert keys == expected and len(keys) == 80
    assert keys[0] == "path|25%|jtc_deployed" and keys[-1] == "R3-R1|100%|cap_only"


# ── the legs and the speed mapping ────────────────────────────────────────────────────────────────────────────


def path_target():
    target = {t.id: t for t in fivebar_targets()}["bam_fivebar/path@nominal"]
    rung = target.rung()
    start = rung.scene.start_q if getattr(rung.scene, "start_q", None) is not None else FIVEBAR_HOME_Q
    return rung.inputs(np.asarray(start, dtype=float))[0][1]


def test_the_path_leg_is_the_benchs_five_bar_target():
    leg = touch().sweep_leg("path")
    reference = path_target()
    np.testing.assert_array_equal(np.asarray(leg.t), np.asarray(reference.t))
    np.testing.assert_array_equal(np.asarray(leg.positions), np.asarray(reference.positions))


@pytest.mark.parametrize("name", LEGS[1:])
def test_a_pose_leg_is_a_one_second_quintic_between_the_real_hovers(name):
    t = touch()
    a, b = name.split("-")
    leg = t.sweep_leg(name)
    start, end = np.asarray(t.touch_pose(a).hover_q), np.asarray(t.touch_pose(b).hover_q)
    times = np.asarray(leg.t)
    assert times[0] == 0.0 and times[-1] == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(np.diff(times), 0.004, atol=1e-9)
    np.testing.assert_allclose(leg.positions[0], start, atol=1e-12)
    np.testing.assert_allclose(leg.positions[-1], end, atol=1e-12)
    np.testing.assert_allclose(leg.velocities[[0, -1]], 0.0, atol=1e-12)
    s = times / 1.0
    shape = 10 * s**3 - 15 * s**4 + 6 * s**5  # rest-to-rest quintic
    np.testing.assert_allclose(leg.positions, start + np.outer(shape, end - start), atol=1e-9)
    np.testing.assert_allclose(leg.effort, FivebarFeedforward("rigid_body")(
        np.asarray(leg.positions), np.asarray(leg.velocities), np.asarray(leg.accelerations)), atol=1e-9)


@pytest.mark.parametrize("name", LEGS)
@pytest.mark.parametrize("fraction", FRACTIONS)
def test_a_fraction_of_rated_is_one_time_scale_set_by_the_binding_joint(name, fraction):
    t = touch()
    base = t.sweep_leg(name)
    scaled = t.sweep_trajectory(name, fraction)
    peaks = np.abs(np.asarray(base.velocities)).max(axis=0)
    k = float(np.max(peaks / (fraction * np.asarray(RATED))))
    assert t.sweep_time_scale(name, fraction) == pytest.approx(k, rel=1e-12)
    np.testing.assert_allclose(scaled.t, np.asarray(base.t) * k, rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(scaled.positions), np.asarray(base.positions))
    ratio = np.abs(np.asarray(scaled.velocities)).max(axis=0) / np.asarray(RATED)
    assert ratio.max() == pytest.approx(fraction, rel=1e-9)  # the binding joint peaks at exactly that fraction
    assert np.all(ratio <= fraction * (1 + 1e-9))
    qdd = np.asarray(scaled.accelerations) if scaled.accelerations is not None else np.gradient(
        np.asarray(scaled.velocities), np.asarray(scaled.t), axis=0)
    np.testing.assert_allclose(scaled.effort, FivebarFeedforward("rigid_body")(
        np.asarray(scaled.positions), np.asarray(scaled.velocities), qdd), atol=1e-9)


# ── the band at a leg's end and its columns ───────────────────────────────────────────────────────────────────


def band_start(leg) -> float:
    tool = tool_position(np.asarray(leg.positions))
    distance = np.linalg.norm(tool - tool[-1], axis=1)
    outside = np.flatnonzero(distance > 0.025)
    return float(leg.t[0] if outside.size == 0 else leg.t[min(outside[-1] + 1, len(leg.t) - 1)])


def lever_joints(q) -> tuple[str, ...]:
    q = np.asarray(q, dtype=float)
    lever = np.array([abs((tool_position(q + step)[2] - tool_position(q - step)[2]) / 2e-6)
                      for step in np.eye(6) * 1e-6])
    return tuple(j for j, v in zip(FIVEBAR_JOINTS, lever, strict=True) if v >= 0.25 * lever.max())


@pytest.mark.parametrize("name", ["R1-R2", "path"])
def test_the_band_is_the_legs_last_25_mm_and_soft_z_05_softens_there(name):
    t = touch()
    fraction = 0.5
    leg = t.sweep_trajectory(name, fraction)
    band = band_start(leg)
    assert t.sweep_band_s(name, fraction) == pytest.approx(band, abs=1e-12)
    end_q = np.asarray(leg.positions[-1])
    assert t.z_joints_at(end_q) == lever_joints(end_q)
    episode = [e for e in t.sweep_episodes() if e.key == f"{name}|50%|soft_z_05"][0]
    message = t.sweep_message(episode)
    nominal = message.nominal()
    assert nominal == leg
    times = np.asarray(nominal.t, dtype=float)
    f = 1.0 - 0.5 * np.clip((times - (band - 0.06)) / 0.06, 0.0, 1.0)
    kp = np.asarray(fivebar_board_config().kp_nm_rad)
    for j, joint in enumerate(FIVEBAR_JOINTS):
        if joint in lever_joints(end_q):
            np.testing.assert_allclose(message.stiffness[:, j], kp[j] * f, rtol=1e-12)
        else:
            assert np.all(np.isnan(message.stiffness[:, j]))
    plain = [e for e in t.sweep_episodes() if e.key == f"{name}|50%|plain"][0]
    wrapped = t.sweep_message(plain)
    assert wrapped.nominal() == leg and wrapped.stiffness is None and wrapped.max_effort is None
    jtc = [e for e in t.sweep_episodes() if e.key == f"{name}|50%|jtc_deployed"][0]
    assert t.sweep_message(jtc) == leg


# ── gates ─────────────────────────────────────────────────────────────────────────────────────────────────────


def gates(row, **kwargs):
    return touch().sweep_gates(row, **kwargs)


def srow(run, **metrics):
    return {"leg": "R1-R2", "fraction": 0.5, "run": run, "metrics": dict(metrics)}


def test_s1_is_exact_parity_and_s2_is_within_10_percent_of_the_jtc():
    jtc = srow("jtc_deployed", tool_p95_mm=2.0, tool_p95_outside_band_mm=1.0)
    (s1,) = gates(srow("plain", command_mismatch_ticks=0))
    assert s1.passed and s1.gate.why.startswith("S1")
    (s1,) = gates(srow("plain", command_mismatch_ticks=1))
    assert not s1.passed
    (s1,) = gates(srow("plain", command_mismatch_ticks=None))
    assert not s1.passed and s1.note == "not measured"
    (s2,) = gates(srow("soft_z_05", tool_p95_outside_band_mm=1.1), jtc_row=jtc)
    assert s2.passed and s2.gate.why.startswith("S2")  # inclusive at 1.10 x
    (s2,) = gates(srow("cap_only", tool_p95_outside_band_mm=1.11), jtc_row=jtc)
    assert not s2.passed
    (s2,) = gates(srow("soft_z_07", tool_p95_outside_band_mm=0.5))
    assert not s2.passed  # no JTC row: not measured
    assert gates(jtc) == ()


# ── on the twin ───────────────────────────────────────────────────────────────────────────────────────────────


def equal_nan(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def test_with_no_columns_the_commands_are_the_jtcs_tick_for_tick_on_the_twin():
    t = touch()
    episodes = {e.run: e for e in t.sweep_episodes() if e.leg == "R2-R3" and e.fraction == 0.25}
    jtc = t.run_sweep_episode(episodes["jtc_deployed"])
    plain = t.run_sweep_episode(episodes["plain"])
    for field in ("cmd_position", "cmd_velocity", "cmd_feedforward", "cmd_stiffness", "cmd_damping",
                  "cmd_max_effort"):
        assert equal_nan(getattr(plain, field), getattr(jtc, field)), field
    assert t.command_mismatch_ticks(plain, jtc) == 0
    soft = t.run_sweep_episode(episodes["soft_z_05"])
    mismatched = t.command_mismatch_ticks(soft, jtc)
    assert mismatched > 0  # the columns changed the stiffness sent: the count can see a difference
    assert not equal_nan(soft.cmd_stiffness, jtc.cmd_stiffness)
    assert math.isfinite(float(np.nanmax(soft.cmd_stiffness)))
