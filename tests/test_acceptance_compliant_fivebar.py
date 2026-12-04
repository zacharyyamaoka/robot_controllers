"""Acceptance 9.3: the five-bar's contact in real units, the gear-torque readout, a stiffness column that really reaches
the boards, a max_effort column that really bounds the motor torque — and free flight unchanged. Ruler, written
2026-12-02 before the build; read-only to the builder.

The free-flight digest below was recorded at robot_controllers ccbdf3e (2026-12-02), BEFORE the build, from
`fivebar_free_flight_digest()` in the common module (run twice, identical).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from robot_msgs.trajectory import JointTrajectory  # noqa: E402

from robot_controllers import controller  # noqa: E402
from robot_controllers.bench.fivebar import (  # noqa: E402
    FIVEBAR_JOINTS,
    FIVEBAR_TRUTH,
    FivebarFeedforward,
    FivebarPlant,
    fivebar_board_config,
)
from robot_controllers.bench.loop import run_episode  # noqa: E402
from robot_controllers.bench.types import HostTiming, Rung, Scene  # noqa: E402
from robot_controllers.registry import JOINT_TRAJECTORY  # noqa: E402

from test_acceptance_compliant_common import compliant_type, fivebar_free_flight_digest  # noqa: E402

FREE_FLIGHT_GOLDEN = "6530a473d2217ec6acc8c74da042fc40c49f40afd2e94ee71a8011648d293fec"
TIMING = HostTiming(rate_hz=50.0, include_compute=False)
GRAVITY = FivebarFeedforward("gravity")


def test_free_flight_with_no_scene_is_unchanged():
    assert fivebar_free_flight_digest() == FREE_FLIGHT_GOLDEN


# ── the scene ─────────────────────────────────────────────────────────────────────────────────────────────────


def contact_scene(belt_top_z_m: float, stiffness_n_m: float, **parts) -> Scene:
    from robot_controllers.bench.fivebar import FivebarContact

    damping = 2.0 * 0.3 * math.sqrt(stiffness_n_m * 1.6)  # amendment 9.6's contact damping rule
    return Scene(belt=True, belt_speed_m_s=0.0, contact_stiffness_n_m=stiffness_n_m,
                 contact_damping_n_s_m=damping, extras={"contact": FivebarContact(belt_top_z_m, **parts)})


def test_the_plant_refuses_a_scene_it_cannot_honour():
    plant = FivebarPlant()
    with pytest.raises(ValueError):
        plant.reset(Scene(belt=True), 0, timing=TIMING, duration_s=0.1)  # a belt, but where?
    with pytest.raises(ValueError):
        plant.reset(dataclasses.replace(contact_scene(-0.7, 2e4), belt_speed_m_s=0.25), 0, timing=TIMING,
                    duration_s=0.1)


# ── a quasi-static press: hover -> grasp in joint space, the belt raised so the grasp is `depth` below it ─────────


def pose():
    from robot_controllers.bench.touch import touch_pose

    return touch_pose("P1")


def press_trajectory(hover_q, grasp_q, *, move_s=2.0, hold_s=1.5, step_s=0.004) -> JointTrajectory:
    t = np.round(np.arange(0.0, move_s + hold_s + step_s / 2, step_s), 12)
    tau = np.clip(t / move_s, 0.0, 1.0)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / move_s
    hover_q, grasp_q = np.asarray(hover_q, float), np.asarray(grasp_q, float)
    q = hover_q + np.outer(s, grasp_q - hover_q)
    qd = np.outer(ds, grasp_q - hover_q)
    effort = GRAVITY(q, np.zeros_like(q), np.zeros_like(q))
    return JointTrajectory(t=t, joint_names=FIVEBAR_JOINTS, positions=q, velocities=qd, effort=effort)


def press(message, scene: Scene, *, frictionless: bool = False, uncapped: bool = False, spec_name=None):
    truth = dataclasses.replace(FIVEBAR_TRUTH, coulomb_nm=(0.0,) * 6) if frictionless else FIVEBAR_TRUTH
    board = fivebar_board_config()
    if uncapped:
        board = dataclasses.replace(board, torque_cap_nm=(200.0,) * 6)
    duration = float(message.nominal().t[-1] if hasattr(message, "nominal") else message.t[-1])
    rung = Rung(
        id="acceptance.press", title="Quasi-static press", box=JOINT_TRAJECTORY, family="contact",
        description="Hover to grasp in joint space, then hold, the grasp below the belt.",
        duration_s=duration, inputs=lambda start_q: [(0.0, message)], scene=scene, timing=TIMING,
        plant="bam_fivebar",
    )
    spec = controller(spec_name or "compliant_trajectory_controller")
    return run_episode(spec, rung, plant_factory=lambda: FivebarPlant(truth=truth, board_config=board))


def last(log, seconds: float):
    return log.t >= log.t[-1] - seconds


@pytest.mark.parametrize("stiffness_n_mm", [20.0, 100.0])
def test_quasi_static_force_over_depth_is_the_configured_stiffness(stiffness_n_mm):
    p = pose()
    trajectory = press_trajectory(p.hover_q, p.grasp_q)
    log = press(compliant_type().plain(trajectory), contact_scene(p.surface_z_m + 0.010, stiffness_n_mm * 1e3))
    assert log.contact_depth_m is not None
    window = last(log, 0.3)
    force = np.linalg.norm(log.contact_force[window], axis=1)
    depth = log.contact_depth_m[window]
    assert force.mean() > 2.0 and depth.mean() > 0.0, "the press must actually press"
    measured = force.mean() / depth.mean()
    assert measured == pytest.approx(stiffness_n_mm * 1e3, rel=0.05)
    assert np.all(log.in_contact[window])
    np.testing.assert_allclose(log.contact_force[window][:, :2], 0.0, atol=1e-6 * force.max())  # a flat belt: +z


def test_a_stiffness_column_really_reaches_the_boards():
    """All six joints' stiffness scaled by s through the column: the tool's Cartesian stiffness scales by s, so a fixed
    10 mm overtravel into a stiff belt presses with ~s times the force. Frictionless drives and uncapped boards, so
    stiction and the caps cannot hide it. Tolerance: the ratio within 0.10 of 0.5 (gravity's own stiffness and the
    belt's give are not scaled)."""
    p = pose()
    trajectory = press_trajectory(p.hover_q, p.grasp_q)
    board = fivebar_board_config()
    n = len(trajectory)
    forces = {}
    for scale in (1.0, 0.5):
        stiffness = np.tile(np.asarray(board.kp_nm_rad) * scale, (n, 1))
        damping = np.tile(np.asarray(board.kd_nm_s_rad), (n, 1))
        message = compliant_type()(trajectory=trajectory, stiffness=stiffness, damping=damping)
        log = press(message, contact_scene(p.surface_z_m + 0.010, 1e5), frictionless=True, uncapped=True)
        np.testing.assert_allclose(log.cmd_stiffness[-1], np.asarray(board.kp_nm_rad) * scale, rtol=1e-12)
        forces[scale] = float(np.linalg.norm(log.contact_force[last(log, 0.3)], axis=1).mean())
    assert forces[1.0] > 3.0
    assert forces[0.5] / forces[1.0] == pytest.approx(0.5, abs=0.10)


def test_a_max_effort_column_really_bounds_the_motor_torque():
    p = pose()
    trajectory = press_trajectory(p.hover_q, p.grasp_q)
    caps = np.array([6.0, 5.0, 4.0, 0.5, 0.4, 0.3])
    scene = contact_scene(p.surface_z_m + 0.030, 1e5)  # a deep press: 30 mm
    plain = press(trajectory, scene, spec_name="joint_trajectory_controller")
    wanted = np.array([np.abs(plain.tau[plain.latched_tick[:, j] >= 0, j]).max() for j in range(6)])
    over = wanted > 1.2 * caps
    assert over.any(), "the press without the column must want more than the column allows somewhere"
    message = compliant_type()(trajectory=trajectory, max_effort=np.tile(caps, (len(trajectory), 1)))
    log = press(message, scene)
    for j in range(6):
        latched = log.latched_tick[:, j] >= 0
        assert np.all(np.abs(log.tau[latched, j]) <= caps[j] + 1e-9), FIVEBAR_JOINTS[j]
    assert log.at_cap[:, over].any(), "the bound must have been active on a joint that wanted more"


# ── the gear torque ───────────────────────────────────────────────────────────────────────────────────────────


def test_the_logged_gear_torque_is_motor_torque_minus_armature_times_acceleration():
    p = pose()
    trajectory = press_trajectory(p.hover_q, p.grasp_q, move_s=0.8, hold_s=0.5)
    log = press(trajectory, contact_scene(p.surface_z_m + 0.010, 1e5), spec_name="joint_trajectory_controller")
    assert log.gear_torque is not None and log.gear_torque.shape == log.tau.shape
    dt = float(np.median(np.diff(log.t)))
    armature = np.asarray(FIVEBAR_TRUTH.armature_kg_m2)
    expected = log.tau[:-1] - armature * (log.qd[1:] - log.qd[:-1]) / dt
    scale = max(1.0, float(np.abs(log.tau).max()))
    np.testing.assert_allclose(log.gear_torque[:-1], expected, rtol=0, atol=1e-9 * scale)
    # the touch makes it differ from the motor torque: a readout equal to tau would pass the line above only by luck
    assert np.abs(log.gear_torque - log.tau).max() > 1e-3
    assert log.contact_force[:, 2].max() > 1.0
