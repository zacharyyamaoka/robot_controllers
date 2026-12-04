"""Acceptance 9.11.1, 9.11.4, 9.11.5 and 9.11.7 (round 2): the five controllers and their exact columns, the real grasp
poses, the enumeration of 726 touch episodes, and how a touch episode selects the lookahead. Ruler round 2, written
2026-12-02 before the round-2 build; read-only to the builder.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from robot_msgs.trajectory import JointTrajectory  # noqa: E402

from robot_controllers.bench.fivebar import (  # noqa: E402
    FIVEBAR_JOINTS,
    FivebarFeedforward,
    closed_qpos,
    fivebar_board_config,
    load_model,
    tool_position,
    tool_tip_below_site_m,
)

from test_acceptance_compliant_common import compliant_type  # noqa: E402

CONTROLLERS = ("jtc_deployed", "soft_z_05", "soft_z_07", "cap_only", "soft_z_03")
MAIN = CONTROLLERS[:4]
SOFT = {"soft_z_03": 0.3, "soft_z_05": 0.5, "soft_z_07": 0.7}
MARGIN = {"j1": 4.0, "j2": 4.0, "c1": 4.0, "w1": 0.45, "w2": 0.45, "w3": 0.45}
SCENES = ("free", "belt", "item_early", "post")
SPEEDS = (10.0, 20.0, 50.0, 100.0, 200.0, 340.0)
STIFFNESSES = (2.7, 20.0)
REACTIONS = ("none", "watch_lift")
POSES = ("R1", "R2", "R3")
LOOKAHEAD_MS = (5.75, 12.5, 12.75, 5.25, 5.5, 5.5)
# CONTRACT §9.11.4, extracted read-only from the run folders by the ruler author (2026-12-02)
REAL = {
    "R1": {"run": "175245", "cycle": 2, "item": "clear_vial", "grasp_t_s": 1074.3427,
           "grasp_q": (-0.030227, 0.475703, 1.202392, 0.620805, 1.688105, -1.268244),
           "real_hover_q": (-0.033870, 0.628046, 1.170274, 0.478816, 1.689351, -1.268628),
           "real_belt_z_m": -0.67502, "z_joints": ("j2", "c1")},
    "R2": {"run": "214256", "cycle": 1, "item": "clear_vial", "grasp_t_s": 104.5624,
           "grasp_q": (-0.274417, 0.677421, 2.227378, 1.518951, 1.523969, -2.869624),
           "real_hover_q": (-0.303850, 0.937814, 2.138024, 1.380413, 1.552251, -2.870583),
           "real_belt_z_m": -0.68539, "z_joints": ("j1", "j2", "c1", "w1")},
    "R3": {"run": "034959", "cycle": 4, "item": "blue_cap", "grasp_t_s": 294.5693,
           "grasp_q": (-0.220057, 0.508683, 2.075131, 1.894488, 1.642948, 2.029239),
           "real_hover_q": (-0.244025, 0.798222, 1.973313, 1.718943, 1.663081, 2.034704),
           "real_belt_z_m": -0.68281, "z_joints": ("j1", "j2", "c1", "w1")},
}
FOLDER = "/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real/pick_loop_full_arm_repick_real_{run}"
DRIVE_JOINTS = ("revolute_3", "revolute_6", "revolute_7", "revolute_11", "revolute_14", "revolute_17")


def touch():
    from robot_controllers.bench import touch as module

    return module


def site_pose(q):
    """Independent oracle: the tool site from the public closed-chain qpos."""
    import mujoco

    model = load_model(nominal=True)
    data = mujoco.MjData(model)
    data.qpos[:] = closed_qpos(q)
    mujoco.mj_kinematics(model, data)
    site = model.site("tool").id
    return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()


def rotation_error(a, b) -> float:
    return float(np.arccos(np.clip((np.trace(a.T @ b) - 1.0) / 2.0, -1.0, 1.0)))


def episode(controller="soft_z_05", scene="belt", speed=100.0, stiffness=20.0, pose="R2", reaction="none",
            lookahead="calibrated"):
    return touch().TouchEpisode(controller, scene, float(speed), None if scene == "free" else
                                (100.0 if scene == "post" else stiffness), pose,
                                "none" if scene == "free" else reaction, lookahead=lookahead)


# ── constants ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_round_2_constants():
    t = touch()
    assert t.STUDY_ROUND == 2
    assert t.SCHEMA == "robot-controllers/touch-2"
    assert t.TOUCH_CONTROLLERS == CONTROLLERS
    assert dict(t.SOFT_FACTORS) == SOFT
    assert {j: float(v) for j, v in t.CAP_ONLY_MARGIN_NM.items()} == MARGIN
    assert t.TOUCH_SCENES == SCENES
    assert tuple(map(float, t.TOUCH_SPEEDS_MM_S)) == SPEEDS
    assert tuple(map(float, t.BELT_STIFFNESS_N_MM)) == STIFFNESSES
    assert t.TOUCH_POSES == POSES
    assert t.REACTIONS == REACTIONS
    assert tuple(float(v) for v in t.TOUCH_LOOKAHEAD_MS) == LOOKAHEAD_MS
    assert "soft_z_capped" not in t.TOUCH_CONTROLLERS


# ── the real poses ────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", POSES)
def test_the_real_pose_table_is_frozen_with_its_source_runs(name):
    real = touch().REAL_POSES[name]
    wanted = REAL[name]
    get = (lambda key: real[key]) if isinstance(real, dict) else (lambda key: getattr(real, key))
    assert str(get("run")) == wanted["run"]
    assert str(get("folder")) == FOLDER.format(run=wanted["run"])
    assert int(get("cycle")) == wanted["cycle"] and get("item") == wanted["item"]
    assert float(get("grasp_t_s")) == pytest.approx(wanted["grasp_t_s"], abs=1e-4)
    np.testing.assert_allclose(get("grasp_q"), wanted["grasp_q"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(get("real_hover_q"), wanted["real_hover_q"], rtol=0, atol=1e-9)
    assert float(get("real_belt_z_m")) == pytest.approx(wanted["real_belt_z_m"], abs=1e-5)


@pytest.mark.parametrize("name", POSES)
def test_each_real_pose_is_in_range_reachable_and_hovers_above_the_belt(name):
    model = load_model(nominal=True)
    pose = touch().touch_pose(name)
    np.testing.assert_allclose(pose.grasp_q, REAL[name]["grasp_q"], rtol=0, atol=1e-12)
    for q in (pose.grasp_q, pose.hover_q, REAL[name]["real_hover_q"]):
        for joint, value in zip(DRIVE_JOINTS, q, strict=True):
            low, high = model.jnt_range[model.joint(joint).id]
            assert low <= value <= high, (name, joint, value)
    grasp, rotation = site_pose(pose.grasp_q)
    np.testing.assert_allclose(pose.grasp_position_m, grasp, atol=1e-9)
    # dispatcher ruler fix (2026-12-02): 1e-9 rad was below this check's own noise floor. rotation_error(R, R) on
    # MuJoCo's matrix at R1 reads 4.71e-8, because trace(R^T R) - 3 = -2.2e-15 and arccos near 1 turns an error e
    # into about sqrt(2e); 1e-6 rad (0.00006 deg) is 20x that floor and still far below any real pose mismatch.
    assert rotation_error(np.asarray(pose.rotation), rotation) < 1e-6
    # the hover: §9.6's IK at G + 50 mm, same orientation; the real hover within 3 mm of it
    hover, hover_rotation = site_pose(pose.hover_q)
    np.testing.assert_allclose(hover, grasp + [0.0, 0.0, 0.050], atol=1e-6)
    assert rotation_error(hover_rotation, rotation) < 1e-6
    real_hover, _ = site_pose(REAL[name]["real_hover_q"])
    assert np.linalg.norm(real_hover - hover) < 0.003
    # the planned surface: the tip at G; the tip at hover 40+ mm above it, and above the run's own belt
    assert pose.surface_z_m == pytest.approx(grasp[2] - tool_tip_below_site_m(pose.grasp_q), abs=1e-12)
    tip_at_hover = hover[2] - tool_tip_below_site_m(pose.hover_q)
    assert tip_at_hover - pose.surface_z_m > 0.040
    assert tip_at_hover > REAL[name]["real_belt_z_m"]
    # the descent's line from 60 mm above to 10 mm below solves: §9.6's trajectory exists at this pose
    message = touch().touch_trajectory(episode(controller="jtc_deployed", pose=name))
    end, _ = site_pose(message.positions[-1])
    np.testing.assert_allclose(end, grasp - [0.0, 0.0, 0.010], atol=2e-5)


@pytest.mark.parametrize("name", POSES)
def test_the_z_joints_follow_the_lever_rule_on_the_real_poses(name):
    q = np.asarray(REAL[name]["grasp_q"], dtype=float)
    lever = np.array([abs((tool_position(q + step)[2] - tool_position(q - step)[2]) / 2e-6)
                      for step in np.eye(6) * 1e-6])
    expected = tuple(j for j, v in zip(FIVEBAR_JOINTS, lever, strict=True) if v >= 0.25 * lever.max())
    assert expected == REAL[name]["z_joints"]  # measured by the ruler author on the round-1 build
    assert touch().z_joints(name) == expected
    assert touch().cap_only_joints(name) == tuple(j for j in FIVEBAR_JOINTS if j in expected or j == "w1")


# ── the five controllers' columns, exactly ────────────────────────────────────────────────────────────────────


def ramp(times, band, floor):
    times = np.asarray(times, dtype=float)
    share = np.clip((times - (band - 0.06)) / 0.06, 0.0, 1.0)
    return 1.0 - (1.0 - floor) * share, share  # f_s(t), λ(t)


@pytest.mark.parametrize("controller", CONTROLLERS)
@pytest.mark.parametrize("scene", ["belt", "post"])
def test_each_controllers_columns_exactly(controller, scene):
    t = touch()
    speed = 340.0 if scene == "post" else 100.0
    message = t.touch_trajectory(episode(controller=controller, scene=scene, speed=speed, pose="R2"))
    nominal = message.nominal() if hasattr(message, "nominal") else message
    if controller == "jtc_deployed":
        assert type(message) is JointTrajectory
        return
    assert isinstance(message, compliant_type())
    board = fivebar_board_config()
    kp, kd, cap = (np.asarray(v, dtype=float) for v in (board.kp_nm_rad, board.kd_nm_s_rad, board.torque_cap_nm))
    times = np.asarray(nominal.t, dtype=float)
    band = math.inf if scene == "post" else 0.2 + 2 * 0.025 / (speed / 1000.0)  # the post has no band: f = 1
    z = set(t.z_joints("R2"))
    n = len(times)
    if controller in SOFT:
        f, _ = ramp(times, band, SOFT[controller])
        stiffness = np.full((n, 6), np.nan)
        damping = np.full((n, 6), np.nan)
        for j, joint in enumerate(FIVEBAR_JOINTS):
            if joint in z:
                stiffness[:, j] = kp[j] * f
                damping[:, j] = kd[j] * np.sqrt(f)
        np.testing.assert_allclose(message.stiffness, stiffness, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(message.damping, damping, rtol=1e-12, equal_nan=True)
        assert message.max_effort is None
    else:  # cap_only
        assert message.stiffness is None and message.damping is None
        _, lam = ramp(times, band, 0.0)
        gravity = np.abs(FivebarFeedforward("gravity")(np.asarray(nominal.positions), np.zeros((n, 6)),
                                                        np.zeros((n, 6))))
        capped = set(t.cap_only_joints("R2"))
        expected = np.full((n, 6), np.nan)
        for j, joint in enumerate(FIVEBAR_JOINTS):
            if joint in capped:
                banded = np.minimum(cap[j], gravity[:, j] + MARGIN[joint])
                expected[:, j] = cap[j] + lam * (banded - cap[j])
        np.testing.assert_allclose(message.max_effort, expected, rtol=1e-12, equal_nan=True)
        if scene == "belt":  # the band really lowers w1's cap under the deployed one
            assert message.max_effort[-1, FIVEBAR_JOINTS.index("w1")] < cap[FIVEBAR_JOINTS.index("w1")] - 0.05


def test_soft_z_03_is_round_1s_soft_z_on_round_1s_pose():
    t = touch()
    one = t.touch_trajectory(t.TouchEpisode("soft_z_03", "belt", 100.0, 20.0, "P2", "none", lookahead="none"))
    board = fivebar_board_config()
    nominal = one.nominal()
    f, _ = ramp(nominal.t, 0.2 + 2 * 0.025 / 0.1, 0.3)
    for j, joint in enumerate(FIVEBAR_JOINTS):
        if joint in t.z_joints("P2"):
            np.testing.assert_allclose(one.stiffness[:, j], board.kp_nm_rad[j] * f, rtol=1e-12)


def test_the_five_controllers_share_one_nominal():
    t = touch()
    reference = t.touch_trajectory(episode(controller="jtc_deployed", scene="belt"))
    for controller in CONTROLLERS:
        for scene in ("free", "belt", "item_early"):
            message = t.touch_trajectory(episode(controller=controller, scene=scene))
            assert (message.nominal() if hasattr(message, "nominal") else message) == reference


# ── the enumeration ───────────────────────────────────────────────────────────────────────────────────────────


def expected_keys() -> list[str]:
    keys = []
    for scene in SCENES:
        for pose in POSES:
            speeds = (340.0,) if scene == "post" else SPEEDS
            stiffnesses = (None,) if scene == "free" else (100.0,) if scene == "post" else STIFFNESSES
            reactions = ("none",) if scene == "free" else REACTIONS
            for speed in speeds:
                for stiffness in stiffnesses:
                    for reaction in reactions:
                        for controller in CONTROLLERS:
                            if controller == "soft_z_03" and not (scene in ("free", "belt") and reaction == "none"):
                                continue
                            k = "-" if stiffness is None else f"{stiffness:g}N/mm"
                            keys.append(f"{controller}|{scene}|{speed:g}mm/s|{k}|{pose}|{reaction}")
    return keys


def test_the_enumeration_is_726_episodes_in_this_order():
    episodes = touch().episodes()
    keys = [e.key for e in episodes]
    assert keys == expected_keys()
    assert len(keys) == len(set(keys)) == 726
    counts = {scene: sum(e.scene == scene for e in episodes) for scene in SCENES}
    assert counts == {"free": 90, "belt": 324, "item_early": 288, "post": 24}
    assert all(e.lookahead == "calibrated" for e in episodes)
    assert {e.controller for e in episodes if e.scene in ("item_early", "post")} == set(MAIN)


# ── selecting the lookahead ───────────────────────────────────────────────────────────────────────────────────


def test_a_calibrated_episode_runs_the_board_gains_layout_with_the_bus_delay_lookahead():
    from robot_controllers.bench.layouts import layout_spec
    from robot_controllers.bench.population import scenario_calibration
    from robot_controllers.timing import BusTiming

    t = touch()
    bus = BusTiming(command_delay_s=0.0055, reply_delay_s=0.0015, jitter_s=0.0, source="twin")
    calibration = scenario_calibration("bam_fivebar", bus, 50.0)
    np.testing.assert_allclose(np.asarray(calibration["lookahead_s"]) * 1e3, LOOKAHEAD_MS, rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(t.touch_lookahead_s()) * 1e3, LOOKAHEAD_MS, rtol=0, atol=1e-9)
    wanted = layout_spec("trajectory", "trajectory", "board_gains", "board", tuple(np.asarray(LOOKAHEAD_MS) / 1e3),
                         "secant_mid_ff", arm="bam_fivebar")
    for controller in CONTROLLERS:
        spec = t.touch_controller_spec(episode(controller=controller))
        assert spec.name == wanted.name, controller
        assert spec.target == wanted.target


def test_lookahead_none_reproduces_round_1s_controllers_and_marks_the_key():
    t = touch()
    plain = episode(controller="jtc_deployed", lookahead="none")
    soft = episode(controller="soft_z_05", lookahead="none")
    assert t.touch_controller_spec(plain).name == "joint_trajectory_controller"
    assert t.touch_controller_spec(soft).name == "compliant_trajectory_controller"
    assert soft.key == "soft_z_05|belt|100mm/s|20N/mm|R2|none|la=none"
    assert episode(controller="soft_z_05").key == "soft_z_05|belt|100mm/s|20N/mm|R2|none"
